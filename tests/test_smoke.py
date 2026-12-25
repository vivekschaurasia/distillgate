def test_package_import() -> None:
    import distillgate

    assert distillgate.__name__ == "distillgate"


def test_embedding_config() -> None:

    from distillgate.config import EXPECTED_DIM, MODEL_NAME

    assert isinstance(MODEL_NAME, str)
    assert len(MODEL_NAME) > 0
    assert isinstance(EXPECTED_DIM, int)
    assert EXPECTED_DIM > 0


def test_retrieval_import() -> None:

    from distillgate.retrieval.retrieval import get_model, get_titles, retrieve

    assert callable(retrieve)
    assert callable(get_model)
    assert callable(get_titles)


def test_api_import() -> None:
    from fastapi import FastAPI

    from distillgate.serving.api import app

    assert isinstance(app, FastAPI)
