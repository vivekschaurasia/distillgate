"""Phase 0 answer endpoint: route -> retrieve -> ground -> cite.

Run it:

    uv run uvicorn distillgate.serving.api:app --port 8000

Call it:

    curl -s localhost:8000/answer -H "Content-Type: application/json" \
         -d '{"query": "do I pay a fee to return something I opened?"}'

Deliberately ugly by Phase 0 rules: there is no micro-batching, no tracing and
no confidence threshold. Model names and limits come from configs/serving.yaml.
P3.1 through P3.6 rebuild this properly. The one thing it does take seriously is loading models
once at startup rather than per request -- doing that wrong makes every call
four seconds slower and would hide the real latency picture.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

import torch
from fastapi import FastAPI, HTTPException
from openai import OpenAI
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from distillgate.config import get_settings
from distillgate.retrieval.retrieval import Hit, get_model, get_titles, retrieve

# serving.retrieval_class is the only class that triggers retrieval. Everything
# else is answered directly by the frontier model. When the label set is
# realigned to the spec, that config value changes -- rag_search retrieves,
# refuse_out_of_scope refuses, sql_lookup queries the orders schema.

SYSTEM_GROUNDED = (
    "You are the Kestrel Supply Co. customer support assistant. "
    "Answer the question using ONLY the numbered sources below. "
    "Cite every source you use inline as [1], [2] and so on. "
    "If the sources do not contain the answer, say you do not have that "
    "information and suggest contacting support. Never guess a policy, "
    "a price, a date or an order detail."
)

SYSTEM_DIRECT = (
    "You are the Kestrel Supply Co. customer support assistant. "
    "Answer briefly and plainly. You have no documents in front of you, so "
    "do not state any Kestrel policy, price or order detail as fact."
)

# Populated once in the lifespan handler, read on every request.
_state: dict[str, Any] = {}


# --------------------------------------------------------------------------
# startup / shutdown
# --------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Settings are read here, at startup, not at import -- so importing this
    # module (as the tests do) needs no config, no .env and no checkpoint.
    settings = get_settings()
    cfg = settings.serving
    router_dir = cfg.router_checkpoint

    if not router_dir.exists():
        raise RuntimeError(
            f"No router checkpoint at {router_dir}. Run the P0.6 training script first."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForSequenceClassification.from_pretrained(router_dir)
    model.to(device)
    model.eval()

    _state["cfg"] = cfg
    _state["device"] = device
    _state["tokenizer"] = AutoTokenizer.from_pretrained(router_dir)
    _state["model"] = model
    # The checkpoint carries its own label map, so there is no second copy of
    # the label order to drift out of sync with training.
    _state["id2label"] = {int(k): v for k, v in model.config.id2label.items()}
    _state["client"] = OpenAI(api_key=settings.require_openai_api_key())

    # Warm everything, so the first real request is not 4s slower than the second.
    get_model()
    get_titles()
    classify("warmup")

    yield

    _state.clear()


app = FastAPI(
    title="DistillGate (Phase 0 vertical slice)",
    description="Throwaway end-to-end demo: route -> retrieve -> grounded answer.",
    version="0.1.0",
    lifespan=lifespan,
)


# --------------------------------------------------------------------------
# schemas
# --------------------------------------------------------------------------


class AnswerRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    # None means "use serving.default_k". The default cannot be written here,
    # because this class body runs at import, before settings are loaded.
    k: int | None = Field(default=None, ge=1, le=20)


class RouteResponse(BaseModel):
    query: str
    route: str
    confidence: float
    distribution: dict[str, float]


class Citation(BaseModel):
    rank: int
    doc_id: str
    position: int
    title: str
    distance: float


class AnswerResponse(BaseModel):
    query: str
    route: str
    confidence: float
    retrieved: bool
    answer: str
    citations: list[Citation]


# --------------------------------------------------------------------------
# pieces
# --------------------------------------------------------------------------


def classify(query: str) -> tuple[str, float, dict[str, float]]:
    """Return (label, confidence, full distribution) for one query."""
    tokenizer = _state["tokenizer"]
    model = _state["model"]
    id2label = _state["id2label"]

    batch = tokenizer(
        query,
        truncation=True,
        max_length=_state["cfg"].max_query_tokens,
        return_tensors="pt",
    ).to(_state["device"])

    with torch.no_grad():
        logits = model(**batch).logits[0]

    probs = torch.softmax(logits.float(), dim=-1)
    best = int(probs.argmax())
    distribution = {id2label[i]: round(float(p), 4) for i, p in enumerate(probs)}
    return id2label[best], round(float(probs[best]), 4), distribution


def build_context(hits: list[Hit]) -> str:
    """Number the chunks so the model can cite them as [1], [2], ..."""
    return "\n\n".join(
        f"[{hit.rank}] {hit.title} ({hit.doc_id}:{hit.position})\n{hit.text}" for hit in hits
    )


def ask_frontier(system: str, user: str) -> str:
    try:
        completion = _state["client"].chat.completions.create(
            model=_state["cfg"].chat_model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
    except Exception as exc:  # noqa: BLE001 - Phase 0: surface it, do not classify it
        raise HTTPException(status_code=502, detail=f"frontier model call failed: {exc}") from exc
    return (completion.choices[0].message.content or "").strip()


# --------------------------------------------------------------------------
# endpoints
# --------------------------------------------------------------------------


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "device": _state.get("device"),
        "router": str(_state["cfg"].router_checkpoint) if "cfg" in _state else None,
        "classes": list(_state.get("id2label", {}).values()),
    }


@app.post("/route", response_model=RouteResponse)
def route(req: AnswerRequest) -> RouteResponse:
    label, confidence, distribution = classify(req.query)
    return RouteResponse(
        query=req.query,
        route=label,
        confidence=confidence,
        distribution=distribution,
    )


@app.post("/answer", response_model=AnswerResponse)
def answer(req: AnswerRequest) -> AnswerResponse:
    cfg = _state["cfg"]
    label, confidence, _ = classify(req.query)

    if label != cfg.retrieval_class:
        return AnswerResponse(
            query=req.query,
            route=label,
            confidence=confidence,
            retrieved=False,
            answer=ask_frontier(SYSTEM_DIRECT, req.query),
            citations=[],
        )

    hits = retrieve(req.query, k=req.k if req.k is not None else cfg.default_k)
    if not hits:
        return AnswerResponse(
            query=req.query,
            route=label,
            confidence=confidence,
            retrieved=True,
            answer="I do not have any documentation covering that. Please contact support.",
            citations=[],
        )

    user = f"Sources:\n\n{build_context(hits)}\n\nQuestion: {req.query}"
    return AnswerResponse(
        query=req.query,
        route=label,
        confidence=confidence,
        retrieved=True,
        answer=ask_frontier(SYSTEM_GROUNDED, user),
        citations=[
            Citation(
                rank=hit.rank,
                doc_id=hit.doc_id,
                position=hit.position,
                title=hit.title,
                distance=round(hit.distance, 4),
            )
            for hit in hits
        ],
    )
