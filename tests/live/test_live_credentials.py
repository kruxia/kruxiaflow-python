"""The clients sign in with a client id and secret, against a real server (#27)."""

import asyncio

import pytest

from kruxiaflow import (
    Activity,
    AsyncKruxiaFlow,
    AuthenticationError,
    KruxiaFlow,
    Workflow,
)

# No server gave this out, so every server refuses it: as it would a token
# that has expired
STALE_TOKEN = "eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJub2JvZHkifQ.c3RhbGU"


def definition(name: str) -> Workflow:
    hello = Activity(
        key="hello",
        worker="std",
        activity_name="echo",
        parameters={"message": "hi"},
        outputs=["echo"],
    )
    return Workflow(name=name, activities=[hello])


def test_a_client_signs_in_and_works(live_url, credentials, unique, ended):
    name = unique("credentials")

    with KruxiaFlow(api_url=live_url, **credentials) as client:
        deployed = client.deploy(definition(name))
        started = client.start_workflow(name)
        assert started["definition_version"] == deployed["version"]
        assert ended(started["workflow_id"])["status"] == "completed"
        output = client.get_activity_output(started["workflow_id"], "hello")

    assert output["output"][0]["value"] == {"message": "hi"}


def test_the_async_client_signs_in_and_works(live_url, credentials, unique):
    name = unique("credentials_async")

    async def run() -> dict:
        async with AsyncKruxiaFlow(api_url=live_url, **credentials) as client:
            await client.deploy(definition(name))
            return await client.start_workflow(name)

    assert asyncio.run(run())["definition_name"] == name


def test_a_client_outlives_a_token_the_server_no_longer_accepts(
    live_url, credentials, unique
):
    """The server refuses the token, the client signs in, the call succeeds."""
    name = unique("credentials_renewed")

    with KruxiaFlow(api_url=live_url, **credentials) as client:
        client.deploy(definition(name))
        # The token the client holds stops being accepted
        client._client.auth._token = STALE_TOKEN
        started = client.start_workflow(name)
        # And it now holds one that is
        assert client._client.auth._token != STALE_TOKEN
        assert client.get_workflow(started["workflow_id"])["definition_name"] == name


def test_a_stale_token_given_with_credentials_is_replaced(
    live_url, credentials, unique
):
    name = unique("credentials_stale")

    async def run() -> dict:
        async with AsyncKruxiaFlow(
            api_url=live_url, api_token=STALE_TOKEN, **credentials
        ) as client:
            return await client.deploy(definition(name))

    assert asyncio.run(run())["name"] == name


def test_a_stale_token_alone_is_refused(live_url, unique):
    with (
        KruxiaFlow(api_url=live_url, api_token=STALE_TOKEN) as client,
        pytest.raises(AuthenticationError),
    ):
        client.deploy(definition(unique("credentials_token_only")))


def test_a_secret_the_server_does_not_know_is_refused(live_url, credentials, unique):
    wrong = {**credentials, "client_secret": "not-the-secret"}

    with (
        KruxiaFlow(api_url=live_url, **wrong) as client,
        pytest.raises(
            AuthenticationError, match="the server refused the client credentials"
        ) as raised,
    ):
        client.deploy(definition(unique("credentials_refused")))

    assert credentials["client_id"] in str(raised.value)
    assert "not-the-secret" not in str(raised.value)
