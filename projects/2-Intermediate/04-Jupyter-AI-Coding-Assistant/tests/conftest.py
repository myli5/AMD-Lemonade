import os

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("ASSISTANT_BACKEND", "mock")

from jupyter_ai_assistant.client import AssistantClient  # noqa: E402
from jupyter_ai_assistant.config import get_settings  # noqa: E402
from jupyter_ai_assistant.llm import MockBackend  # noqa: E402
from jupyter_ai_assistant.server import create_app  # noqa: E402


@pytest.fixture
def app():
    return create_app(get_settings(), backend=MockBackend())


@pytest.fixture
def api(app):
    with TestClient(app) as c:
        yield c


@pytest.fixture
def assistant_client(api):
    """AssistantClient whose HTTP calls go straight into the in-process FastAPI app."""
    c = AssistantClient(base_url="http://testserver")
    c._http = api
    return c


@pytest.fixture
def shell(assistant_client):
    """A real IPython shell with the extension loaded against the in-process API."""
    from IPython.core.interactiveshell import InteractiveShell

    import jupyter_ai_assistant

    sh = InteractiveShell.instance()
    sh.reset()
    # Notebook frontends store every cell in In[]; make the test shell do the same.
    original = sh.run_cell
    sh.run_cell = lambda src, **kw: original(src, **{"store_history": True, **kw})
    jupyter_ai_assistant.load_ipython_extension(sh)
    jupyter_ai_assistant.get_session()._client = assistant_client
    yield sh
    jupyter_ai_assistant.unload_ipython_extension(sh)
    del sh.run_cell
