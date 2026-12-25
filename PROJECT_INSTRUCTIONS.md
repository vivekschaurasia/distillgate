# DistillGate — Build Instructions

> **Status:** Not started · **Owner:** you (all code) · **Assistant role:** advisor only — no file edits, no code written for you. Ask for design review, debugging help, explanations, and critique of your numbers.
>
> **After v1 is complete, read `PROJECT_INSTRUCTIONS_V2.md`.** Part A of that document amends this one (scope cuts and a corrected latency SLA) and applies **immediately**, before Phase 1.

---

## 0. Ground Rules (read once, obey always)

1. **No fabricated metrics.** Every number in README, reports, or your resume must be printed by code you ran. If you can't re-run it, delete it.
2. **No notebooks as deliverables.** `src/` layout, type hints, Pydantic v2 models, pytest. Notebooks only for throwaway exploration, and they stay out of git.
3. **No black-box trainers.** Write the PyTorch training loop yourself (optimizer, scheduler, AMP, grad accumulation, early stop). You may use `transformers` for model/tokenizer loading only.
4. **Config over constants.** Thresholds, batch sizes, paths, model names live in YAML + Pydantic settings. Nothing hardcoded in training or serving code.
5. **Smoke mode everywhere.** Every script takes `--limit N` so you can run the whole pipeline end-to-end on 200 rows in under 2 minutes before burning GPU hours.
6. **Phase gates are real.** Do not start Phase N+1 until Phase N's exit criteria are checked off in this file.
7. **Commit discipline.** Small commits, conventional messages, one PR per logical change. The CI gate you build in Phase 4 is useless if you push straight to `main`.

---

## 1. What You Are Building

A system that replaces expensive frontier-LLM calls in an Agentic RAG pipeline with small, self-hosted, fine-tuned PyTorch models — and an automated CI gate that refuses to merge a model change unless it is **statistically** proven better.

Three components, one pipeline:

| # | Component | What it does |
|---|-----------|--------------|
| 1 | **Router** (ModernBERT-base, 149M) | Classifies a query into `rag_search` / `sql_lookup` / `direct_answer` / `refuse_out_of_scope`, with a calibrated confidence. Low confidence → escalate to frontier LLM. |
| 2 | **Reranker** (gte-reranker-modernbert-base) | Cross-encodes (query, chunk) pairs from hybrid retrieval, reorders top-20 → top-5. Low top-1 score → refuse instead of hallucinating. |
| 3 | **The Gate** (GitHub Actions) | Evaluates every candidate checkpoint/threshold/prompt on accuracy, nDCG, refusal, calibration, p95 latency, and cost. Blocks the merge on statistically significant regression. |

**All four router classes are required.** None may be cut; see D1 in `PHASES.md`.

**Domain:** E-commerce / FinTech customer-ops assistant (policy & product questions via RAG, order/inventory metrics via SQL tool, refusal for out-of-scope and adversarial prompts).

---

## 2. Repository Layout (target)

```
distillgate/
├── src/distillgate/
│   ├── config/           # Pydantic settings, YAML configs, threshold registry
│   ├── data/             # ingestion, chunking, synthetic labeling, group-aware splitting, orders seed
│   ├── retrieval/        # pgvector dense, tsvector/BM25 lexical, RRF fusion, hard-negative mining
│   ├── models/           # router.py, reranker.py, losses.py (focal, KD, listnet, margin)
│   ├── training/         # train_router.py, train_reranker.py, loop.py, calibration.py
│   ├── export/           # onnx_export.py, quantize.py, parity_check.py
│   ├── serving/          # FastAPI app, schemas, batching, fallback policy, otel setup
│   ├── eval/             # metrics, slices, bootstrap.py, mcnemar.py, judge_cache.py
│   └── report/           # Jinja2 + plotly HTML report generator
├── tests/                # pytest; unit tests for losses, RRF, splits, stats, schemas
├── data/                 # gitignored; raw/, interim/, processed/, splits/
├── configs/              # router.yaml, reranker.yaml, serving.yaml, gate.yaml
├── docker/               # Dockerfile.api, docker-compose.yml, init.sql (pgvector), orders_schema.sql (ops)
├── loadtest/             # k6 scripts + SLA thresholds
├── .github/workflows/    # ci.yml, gate.yml, pages.yml
├── Makefile              # train, export-onnx, eval, load-test, report, up, down
└── README.md             # architecture diagram + benchmark table + Pages link
```

---

## 3. Phases

### Phase 1 — Foundation & Data (no ML yet)

**Build:**
- Repo scaffold, `pyproject.toml` (uv), ruff + mypy + pre-commit, pytest skeleton.
- `docker-compose.yml`: Postgres 16 + pgvector, MLflow server, (later) API + Jaeger.
- Schema, `public`: `documents`, `chunks(embedding vector(768), tsv tsvector)`, `queries`, `labels`. GIN index on `tsv`, HNSW index on `embedding`.
- Schema, `ops` — **the tables `sql_lookup` reads**: `products`, `customers`, `orders`, `order_items`, `returns`, `inventory`, plus the `order_summary` and `inventory_status` views. Built by `docker/orders_schema.sql`, seeded deterministically by `src/distillgate/data/seed_orders.py`, described for the text-to-SQL prompt in `prompts/orders_schema.md`. The tool connects as `distill_ro`: `SELECT` on `ops` only, read-only transactions, 5s statement timeout, no access to `chunks`. A refusal is not a security control; the grant is.
- Corpus ingestion + chunking (400–600 tokens, 15% overlap). Store `source_id`, `doc_id`, `chunk_id`.
- Dataset build: 10k–25k labeled examples. Mix public subsets (MS MARCO, HotpotQA, ToolBench) with synthetic domain data labeled by a frontier LLM (the **teacher**). **Save teacher logits/top-k probabilities** — you need them for distillation in Phase 2.
- **Group-aware splitting** by `template_id` + `source_doc_id` so no query template or source document appears in two splits.
  - `train` · `dev` (tuning + calibration) · `protected_safeguard` (injection, unanswerable, out-of-scope — zero tolerance) · `locked_holdout` (CI only; you never look at it).
- Leakage test in `tests/`: asserts zero `template_id`/`doc_id` overlap across splits. This test must fail loudly if you regenerate data badly.
- `sql_lookup` data: NL questions over `ops` carrying **gold result sets, not gold SQL strings** — many queries are correct for one question, so string match measures nothing. Plus a SQL injection slice in `protected_safeguard`.

**Exit criteria:**
- [ ] `docker compose up` gives a working Postgres with indexed chunks.
- [ ] `make data` reproducibly regenerates all four splits from a fixed seed.
- [ ] Leakage test passes; split sizes and class balance printed to a `data_card.md`.
- [ ] Hybrid retrieval (BM25 + dense + RRF) returns top-20 for any query; baseline nDCG@5 / MRR@5 recorded. **This is the number the reranker must beat.**
- [ ] `ops` schema applies to a fresh container unattended; `seed_orders.py` reseeds byte-identically; `sql_lookup` queries labeled and executing; injection slice mutates nothing.

---

### Phase 2 — PyTorch Training, Distillation, Calibration, ONNX

**Build:**
- Shared training loop: bf16/fp16 AMP, gradient accumulation, cosine schedule with warmup, early stopping on dev metric, deterministic seeding, checkpoint-best.
- **Router:** ModernBERT-base + classification head. Loss = `α · FocalLoss(hard labels) + (1-α) · τ² · KL(student_logits/τ ‖ teacher_logits/τ)`. Tune `α`, `τ` on dev.
- **Reranker:** cross-encoder. Loss = pairwise margin ranking or ListNet or InfoNCE. **Hard negatives mined from your own hybrid retriever** (high-rank, wrong-doc chunks) — random negatives will make your nDCG lift look fake.
- **Temperature scaling:** fit a single scalar `T` on dev by minimizing NLL. Report ECE (15-bin) and reliability diagrams before/after.
- **Threshold calibration:** sweep `τ_route` and `τ_rerank` on dev to hit the escalation/refusal targets. Freeze them in `configs/`.
- **MLflow:** every run logs params, loss curves, per-slice metrics, calibration plots, checkpoint artifact.
- **ONNX export:** opset-fixed export + dynamic axes; FP16 and INT8 dynamic quantization. **Parity check:** max logit delta between PyTorch and ONNX on 1k samples; fail if accuracy drift > 0.5%.

**Exit criteria:**
- [ ] Router ≥ 92% Macro-F1 on `dev`, within 1.5% of teacher.
- [ ] Reranker nDCG@5 lift ≥ +8% over Phase 1 hybrid baseline.
- [ ] ECE < 0.03 post-temperature-scaling, with before/after diagrams in MLflow.
- [ ] Benchmark table: PyTorch FP32 vs ONNX FP32 vs FP16 vs INT8 — p50/p95 latency, RPS, memory, accuracy delta.

---

### Phase 3 — Serving, Orchestration, Observability, Load

**Build:**
- Async FastAPI: `POST /route`, `POST /rerank`, `POST /answer` (full pipeline). Pydantic v2 strict in/out, no `Any`.
- ONNX Runtime sessions loaded once at startup; **micro-batching** (collect requests for ~5ms, batch, scatter results).
- Fallback policy, implemented as a single testable function:
  - `router_conf < τ_route` → escalate to frontier LLM.
  - `rerank_top1 < τ_rerank` → return `insufficient_evidence` refusal with the attempted sources.
  - Else → local answer with citations from top-K reranked chunks.
- OpenTelemetry spans around: retrieve → route → rerank → fallback → generate. Each span carries latency, token counts, estimated USD. Export to Jaeger in compose.
- Dockerfile for the API (multi-stage, non-root, healthcheck). Everything runs via `docker compose up`.
- k6 scripts: ramp to target VUs, 3,000–5,000 requests, thresholds on `p95 < 60ms` and `error_rate == 0`.

**Exit criteria:**
- [ ] `docker compose up` → working demo, one command, no manual steps.
- [ ] k6 run: 0% errors, p95 < 60ms for route+rerank. Raw k6 summary committed to `loadtest/results/`.
- [ ] Traces visible in Jaeger with per-stage latency and cost attribution.
- [ ] ≥ 80% of dev traffic handled locally, ≥ 96% end-to-end accuracy, ≥ 80% measured API cost reduction vs all-frontier baseline.

---

### Phase 4 — The Statistical Gate

**Build:**
- `make eval`: runs candidate vs. production baseline on `dev`, `locked_holdout`, `protected_safeguard`.
- **Deterministic replay:** cache every LLM judge/fallback call keyed by SHA256 of (model, prompt, params). CI must be reproducible and nearly free.
- **Statistics (non-negotiable):**
  - Paired bootstrap resampling (10k resamples) → CI on the metric delta.
  - McNemar's test on paired per-example correctness.
  - **Accept only if:** significant improvement on `dev` (p < 0.05) **AND** holds on `locked_holdout` **AND** zero degradation on `protected_safeguard` **AND** latency/cost SLA met.
- **Slices:** `head_queries`, `long_tail_queries`, `multi_hop`, `unanswerable`, `adversarial_injection` — metrics reported per slice, with slice-level diffs.
- GitHub Actions `gate.yml`: triggers on PRs touching checkpoints, thresholds, retrieval config, or prompts. Runs eval + k6 against the built container. Posts a PR comment with the verdict table. Fails the job on rejection.
- `pages.yml`: generates the HTML report (confusion matrices, reliability diagrams, latency/cost Pareto, slice diffs) and publishes to GitHub Pages.

**Adversarial self-test (the proof that the gate works):**
Run 5–7 candidates through the gate as real PRs, including **3 deliberately broken ones**:
1. INT8 checkpoint that silently destroys calibration (ECE blows up, accuracy barely moves).
2. Prompt/threshold tweak that breaks refusal on unanswerable queries.
3. A larger/slower model that is slightly more accurate but breaches the p95 SLA.

**Exit criteria:**
- [ ] Gate rejected 3/3 flawed candidates, with the rejection reason visible in CI logs.
- [ ] Gate accepted the one statistically superior candidate.
- [ ] Live GitHub Pages report, linkable from a resume.
- [ ] README with architecture diagram, benchmark table, and the gate verdict screenshots.

---

## 4. Acceptance Criteria (final, on `locked_holdout`)

| Metric | Target |
|---|---|
| Router Macro-F1 | ≥ 92%, within 1.5% of teacher |
| `sql_lookup` execution accuracy | ≥ 90% exact result-set match on the SQL slice |
| Reranker nDCG@5 lift | +8% to +15% over hybrid baseline |
| Citation grounding validity | ≥ 95% |
| `protected_safeguard` pass rate | 100% (≥ 95% refusal on unanswerable, zero regressions) |
| ECE after temperature scaling | < 0.03 |
| Local handling rate | ≥ 80% of traffic |
| End-to-end system accuracy | ≥ 96% |
| API cost reduction | ≥ 80% |
| p95 latency (route + rerank) | < 60ms, 0% errors over 3k–5k requests |

---

## 5. Time Budget

Focused hours, assuming you already know Python well and have used PyTorch at least once.

| Phase | Hours | Notes |
|---|---|---|
| 1 — Foundation & data | 35–45 | Dataset construction and leak-free splits are the biggest hidden cost |
| 2 — Training & ONNX | 40–55 | Plus GPU wall-clock (not hands-on): ~4–10h per full training sweep |
| 3 — Serving & load | 35–45 | Micro-batching and hitting p95 < 60ms will eat a weekend |
| 4 — Gate & report | 35–45 | Stats are quick; CI plumbing and the HTML report are not |
| Polish (README, diagram, demo) | 10–15 | |
| **Total** | **155–205 h** | |

| Pace | Calendar time |
|---|---|
| Full-time (40 h/wk) | **4–5 weeks** |
| Serious side project (20 h/wk) | **8–10 weeks** |
| Evenings + weekends (10–12 h/wk) | **14–18 weeks** |

Add ~20% if this is your first time with pgvector, ONNX Runtime, or GitHub Actions.

---

## 6. Open Questions (answer before Phase 1 code)

- [ ] Compute: local GPU (model + VRAM?) or cloud (Colab Pro / RunPod / Lambda)?
- [ ] Teacher LLM: which provider/model, and what's the labeling budget ceiling?
- [ ] Dev environment: WSL2 Ubuntu or native Windows? (WSL2 strongly recommended — Docker, make, k6, and ONNX GPU builds all behave better there.)
- [ ] Public GitHub repo from day one (needed for free Actions minutes + Pages)?

---

## 7. Failure Modes to Watch

- **Leakage.** If dev and holdout numbers are suspiciously identical, your split is broken. Re-run the leakage test.
- **Fake nDCG lift.** Random negatives → easy wins that collapse on real traffic. Mine hard negatives from your own retriever.
- **Calibration rot after quantization.** INT8 can leave accuracy intact while wrecking confidence. Always re-measure ECE post-export.
- **Gate that never rejects.** If your first 3 broken candidates all pass, your gate is decoration. Make them pass only when they should.
- **Teacher contamination.** If the teacher labeled an example that ends up in `locked_holdout`, your "beats the teacher" claim is meaningless. Track teacher-labeled example IDs.
