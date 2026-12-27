"""A worker built with this SDK, against a real server.

The worker gets a token with its client id and secret, polls for an activity
of its type, runs it and reports the result; the workflow then completes with
the activity's output.
"""

import asyncio

import pytest

from kruxiaflow import Activity, AsyncKruxiaFlow, Input, Workflow
from kruxiaflow.worker import (
    ActivityContext,
    ActivityRegistry,
    ActivityResult,
    WorkerConfig,
    WorkerManager,
    activity,
)


@pytest.fixture
def no_worker_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """The worker's settings come from the test, not from the shell running it."""
    for name in ("API_URL", "CLIENT_ID", "CLIENT_SECRET", "WORKER", "WORKER_ID"):
        monkeypatch.delenv(f"KRUXIAFLOW_{name}", raising=False)


@activity()
async def double(params: dict, ctx: ActivityContext) -> ActivityResult:
    return ActivityResult.value("result", params["n"] * 2)


async def run_with_a_worker(
    url: str, worker: str, token: str, credentials: dict[str, str]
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


@pytest.mark.usefixtures("no_worker_env")
def test_a_worker_runs_an_activity_and_the_workflow_completes(
    live_url, token, credentials, unique
):
    output = asyncio.run(
        run_with_a_worker(live_url, unique("worker"), token, credentials)
    )

    assert output["output"][0] == {"name": "result", "type": "value", "value": 42}
