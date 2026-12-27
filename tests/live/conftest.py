"""Fixtures for the live tests: the SDK against a real Kruxia Flow server.

The tests here are skipped unless `KRUXIAFLOW_LIVE_URL` names a server, so a
plain `pytest` needs no server. `tests/live/compose.yml` starts one.
"""

import os
import time
import uuid
from collections.abc import Callable, Iterator

import httpx
import pytest

from kruxiaflow import KruxiaFlow

LIVE_URL = os.environ.get("KRUXIAFLOW_LIVE_URL", "").rstrip("/")
# A server started as `kruxiaflow serve --insecure-dev` (compose: kruxiaflow-dev)
LIVE_DEV_URL = os.environ.get("KRUXIAFLOW_LIVE_DEV_URL", "").rstrip("/")
# The credentials tests/live/compose.yml seeds
CLIENT_ID = os.environ.get("KRUXIAFLOW_LIVE_CLIENT_ID", "kruxiaflow-live")
CLIENT_SECRET = os.environ.get(
    "KRUXIAFLOW_LIVE_CLIENT_SECRET", "kruxiaflow-live-secret"
)
# How long to wait for a server that is still starting
STARTUP_SECONDS = float(os.environ.get("KRUXIAFLOW_LIVE_STARTUP_SECONDS", "90"))

ENDED = ("completed", "failed", "cancelled")


def pytest_collection_modifyitems(config, items):
    if LIVE_URL:
        return
    skip = pytest.mark.skip(reason="KRUXIAFLOW_LIVE_URL is not set: no server to test")
    for item in items:
        if "tests/live/" in item.nodeid.replace("\\", "/"):
            item.add_marker(skip)


@pytest.fixture(scope="session")
def live_url() -> str:
    return LIVE_URL


@pytest.fixture(scope="session")
def token(live_url: str) -> str:
    """A token from the server, waiting for the server to be up first."""
    deadline = time.monotonic() + STARTUP_SECONDS
    last = "no answer"
    while True:
        try:
            response = httpx.post(
                f"{live_url}/api/v1/oauth/token",
                data={
                    "grant_type": "client_credentials",
                    "client_id": CLIENT_ID,
                    "client_secret": CLIENT_SECRET,
                },
                timeout=5,
            )
            if response.status_code == 200:
                return response.json()["access_token"]
            last = f"{response.status_code} {response.text[:200]}"
        except httpx.HTTPError as error:
            last = f"{type(error).__name__}: {error}"
        if time.monotonic() > deadline:
            pytest.fail(
                f"No token from {live_url} after {STARTUP_SECONDS:.0f} s: {last}"
            )
        time.sleep(1)


@pytest.fixture(scope="session")
def dev_url() -> str:
    """The insecure-dev server, once it answers; skipped if none is named."""
    if not LIVE_DEV_URL:
        pytest.skip("KRUXIAFLOW_LIVE_DEV_URL is not set: no insecure-dev server")
    deadline = time.monotonic() + STARTUP_SECONDS
    while True:
        try:
            # Any answer will do: the server is up
            httpx.get(f"{LIVE_DEV_URL}/api/v1/workflows", timeout=5)
            return LIVE_DEV_URL
        except httpx.HTTPError as error:
            if time.monotonic() > deadline:
                pytest.fail(
                    f"No answer from {LIVE_DEV_URL} after "
                    f"{STARTUP_SECONDS:.0f} s: {type(error).__name__}: {error}"
                )
            time.sleep(1)


@pytest.fixture(scope="session")
def credentials() -> dict[str, str]:
    """The client the server that requires authentication was seeded with."""
    return {"client_id": CLIENT_ID, "client_secret": CLIENT_SECRET}


@pytest.fixture
def no_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """No token in the environment, whatever the shell running the tests has."""
    monkeypatch.delenv("KRUXIAFLOW_TOKEN", raising=False)


@pytest.fixture
def client(live_url: str, token: str) -> Iterator[KruxiaFlow]:
    with KruxiaFlow(api_url=live_url, api_token=token) as client:
        yield client


@pytest.fixture
def unique() -> Callable[[str], str]:
    """A definition name no earlier run has used, so every run deploys anew."""
    run = uuid.uuid4().hex[:8]
    return lambda name: f"live_{name}_{run}"


@pytest.fixture
def ended(client: KruxiaFlow) -> Callable[..., dict]:
    """Wait for a workflow and all its activities to end; return its status."""

    def wait(workflow_id: str, seconds: float = 30.0) -> dict:
        deadline = time.monotonic() + seconds
        while True:
            workflow = client.get_workflow(workflow_id)
            settled = all(
                activity["status"] in ("completed", "failed", "skipped")
                for activity in workflow.get("activities", [])
            )
            if workflow["status"] in ENDED and settled:
                return workflow
            if time.monotonic() > deadline:
                pytest.fail(f"Workflow {workflow_id} has not ended: {workflow}")
            time.sleep(0.1)

    return wait
