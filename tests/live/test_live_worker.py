"""A worker built with this SDK, against real servers (#4).

A worker with credentials gets a token and runs activities for a server that
requires authentication. A worker with none sends no token, which is what a
server started with `kruxiaflow serve --insecure-dev` accepts; that server
refuses credentials it does not know, so made-up ones are no way in.
"""

import asyncio

import pytest

from kruxiaflow import Activity, AsyncKruxiaFlow, Input, Workflow
from kruxiaflow.worker import (
    ActivityContext,
    ActivityRegistry,
    ActivityResult,
    AuthenticationError,
    WorkerApiClient,
    WorkerConfig,
    WorkerManager,
    activity,
)

pytestmark = pytest.mark.usefixtures("no_token", "no_worker_env")


@pytest.fixture
def no_worker_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """The worker's settings come from the test, not from the shell running it."""
    for name in ("API_URL", "CLIENT_ID", "CLIENT_SECRET", "WORKER", "WORKER_ID"):
        monkeypatch.delenv(f"KRUXIAFLOW_{name}", raising=False)


@activity()
async def double(params: dict, ctx: ActivityContext) -> ActivityResult:
    return ActivityResult.value("result", params["n"] * 2)


async def run_with_a_worker(
    url: str, worker: str, token: str | None, **credentials: str
) -> dict:
    """Deploy a workflow for `worker`, run a worker of that type, return the output."""
    step = Activity(
        key="double",
        worker=worker,
        activity_name="double",
        parameters={"n": Input("n")},
        outputs=["result"],
    )
    config = WorkerConfig(api_url=url, worker=worker, poll_interval=0.05, **credentials)
    registry = ActivityRegistry()
    registry.register(double, config.worker)
    manager = WorkerManager(config, registry)

    async with AsyncKruxiaFlow(api_url=url, api_token=token) as client:
        await client.deploy(Workflow(name=worker, activities=[step]))
        started = await client.start_workflow(worker, inputs={"n": 21})
        await manager.start()
        try:
            for _ in range(300):
                workflow = await client.get_workflow(started["workflow_id"])
                if workflow["status"] in ("completed", "failed"):
                    break
                await asyncio.sleep(0.1)
            assert workflow["status"] == "completed", workflow
            return await client.get_activity_output(started["workflow_id"], "double")
        finally:
            await manager.stop()


def test_a_worker_with_no_credentials_runs_activities_for_a_dev_server(dev_url, unique):
    output = asyncio.run(run_with_a_worker(dev_url, unique("worker"), None))

    assert output["output"][0] == {"name": "result", "type": "value", "value": 42}


def test_a_worker_with_credentials_runs_activities(
    live_url, token, credentials, unique
):
    output = asyncio.run(
        run_with_a_worker(live_url, unique("worker"), token, **credentials)
    )

    assert output["output"][0] == {"name": "result", "type": "value", "value": 42}


def test_no_credentials_on_a_server_that_requires_them_says_so(live_url):
    async def poll() -> None:
        client = WorkerApiClient(api_url=live_url)
        try:
            await client.poll_activities("live_worker", "worker_1", 1)
        finally:
            await client.close()

    with pytest.raises(AuthenticationError) as raised:
        asyncio.run(poll())

    assert "KRUXIAFLOW_CLIENT_ID and KRUXIAFLOW_CLIENT_SECRET" in str(raised.value)


def test_a_dev_server_refuses_credentials_it_does_not_know(dev_url):
    """Why a worker needs to be able to run with none."""

    async def poll() -> None:
        client = WorkerApiClient(
            api_url=dev_url, client_id="made-up", client_secret="made-up"
        )
        try:
            await client.poll_activities("live_worker", "worker_1", 1)
        finally:
            await client.close()

    with pytest.raises(AuthenticationError, match="Token request failed: 401"):
        asyncio.run(poll())
