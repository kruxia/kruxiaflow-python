"""The clients and a server started with `kruxiaflow serve --insecure-dev` (#3).

Such a server accepts a request that carries no token, and still refuses one
that carries a token it does not know. So a client has to be able to send no
`Authorization` header at all.
"""

import asyncio
import time

import pytest

from kruxiaflow import (
    Activity,
    AsyncKruxiaFlow,
    AuthenticationError,
    KruxiaFlow,
    Workflow,
)


def definition(name: str) -> Workflow:
    hello = Activity(
        key="hello",
        worker="std",
        activity_name="echo",
        parameters={"message": "hi"},
        outputs=["echo"],
    )
    return Workflow(name=name, activities=[hello])


def test_a_client_with_no_token_works(dev_url, unique):
    name = unique("dev")

    with KruxiaFlow(api_url=dev_url) as client:
        deployed = client.deploy(definition(name))
        started = client.start_workflow(name)
        assert started["definition_version"] == deployed["version"]

        deadline = time.monotonic() + 30
        while client.get_workflow(started["workflow_id"])["status"] != "completed":
            assert time.monotonic() < deadline, "the workflow has not completed"
            time.sleep(0.1)
        output = client.get_activity_output(started["workflow_id"], "hello")

    assert output["output"][0]["value"] == {"message": "hi"}


def test_the_async_client_with_no_token_works(dev_url, unique):
    name = unique("dev_async")

    async def run() -> dict:
        async with AsyncKruxiaFlow(api_url=dev_url) as client:
            await client.deploy(definition(name))
            return await client.start_workflow(name)

    assert asyncio.run(run())["definition_name"] == name


def test_a_token_the_dev_server_does_not_know_is_refused(dev_url, unique):
    """Which is why a made-up token is no way to reach such a server."""
    with (
        KruxiaFlow(api_url=dev_url, api_token="made-up") as client,
        pytest.raises(AuthenticationError),
    ):
        client.deploy(definition(unique("dev_refused")))


def test_no_credentials_on_a_server_that_requires_them_says_so(live_url, unique):
    with (
        KruxiaFlow(api_url=live_url) as client,
        pytest.raises(AuthenticationError, match="no credentials were set") as raised,
    ):
        client.deploy(definition(unique("no_token")))

    assert "KRUXIAFLOW_CLIENT_SECRET" in str(raised.value)
    assert "KRUXIAFLOW_TOKEN" in str(raised.value)
