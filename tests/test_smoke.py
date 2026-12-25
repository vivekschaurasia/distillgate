def test_package_import() -> None:
    import distillgate

    assert distillgate.__name__ == "distillgate"


def test_embedding_config() -> None:

    from distillgate.config import get_settings

    retrieval = get_settings().retrieval

    assert isinstance(retrieval.embedding_model, str)
    assert len(retrieval.embedding_model) > 0
    assert isinstance(retrieval.embedding_dim, int)
    assert retrieval.embedding_dim > 0


def test_retrieval_import() -> None:

    from distillgate.retrieval.retrieval import get_model, get_titles, retrieve

    assert callable(retrieve)
    assert callable(get_model)
    assert callable(get_titles)


def test_api_import() -> None:
    from fastapi import FastAPI

    from distillgate.serving.api import app

    assert isinstance(app, FastAPI)
