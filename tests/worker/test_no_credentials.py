"""A worker with no credentials, for a `--insecure-dev` server (#4).

Such a server accepts a request with no `Authorization` header and refuses a
client id and secret it does not know. So a worker has to be able to run with
no credentials: asking for no token, and sending no header.
"""

import logging
import os
from unittest import mock
from uuid import uuid4

import httpx
import pytest
from pydantic import ValidationError
from pytest_httpx import HTTPXMock

from kruxiaflow.worker import (
    ActivityRegistry,
    AuthenticationError,
    ConfigError,
    WorkerApiClient,
    WorkerConfig,
    WorkerManager,
)
from kruxiaflow.worker.client import NO_CREDENTIALS_MESSAGE
from kruxiaflow.worker.poller import WorkerPoller

URL = "http://localhost:8080"
ENV = {"KRUXIAFLOW_API_URL": URL}


def config(**kwargs) -> WorkerConfig:
    with mock.patch.dict(os.environ, {}, clear=True):
        return WorkerConfig(api_url=URL, worker="test", **kwargs)


class TestConfig:
    def test_neither_is_accepted(self):
        settings = config()

        assert settings.client_id is None
        assert settings.client_secret is None
        assert settings.has_credentials is False

    def test_both_are_accepted(self):
        settings = config(client_id="worker", client_secret="secret")

        assert settings.has_credentials is True

    def test_neither_in_the_environment(self):
        with mock.patch.dict(os.environ, ENV, clear=True):
            assert WorkerConfig().has_credentials is False

    def test_an_empty_variable_is_one_that_is_not_set(self):
        """`KRUXIAFLOW_CLIENT_ID=` in a shell, or `${UNSET}` in a compose file."""
        env = {**ENV, "KRUXIAFLOW_CLIENT_ID": "", "KRUXIAFLOW_CLIENT_SECRET": ""}
        with mock.patch.dict(os.environ, env, clear=True):
            settings = WorkerConfig()

        assert settings.client_id is None
        assert settings.has_credentials is False

    @pytest.mark.parametrize(
        ("given", "missing"),
        [
            ("KRUXIAFLOW_CLIENT_ID", "KRUXIAFLOW_CLIENT_SECRET"),
            ("KRUXIAFLOW_CLIENT_SECRET", "KRUXIAFLOW_CLIENT_ID"),
        ],
    )
    def test_one_without_the_other_is_an_error(self, given, missing):
        with (
            mock.patch.dict(os.environ, {**ENV, given: "value"}, clear=True),
            pytest.raises(ValidationError) as raised,
        ):
            WorkerConfig()

        message = str(raised.value)
        assert f"{given} is set and {missing} is not" in message
        assert "--insecure-dev" in message

    def test_an_empty_secret_beside_an_id_is_an_error(self):
        """As when a compose file's `${WORKER_SECRET}` is not set."""
        env = {**ENV, "KRUXIAFLOW_CLIENT_ID": "worker", "KRUXIAFLOW_CLIENT_SECRET": ""}
        with (
            mock.patch.dict(os.environ, env, clear=True),
            pytest.raises(ValidationError, match="KRUXIAFLOW_CLIENT_SECRET is not"),
        ):
            WorkerConfig()


class TestClient:
    def test_one_credential_without_the_other_is_an_error(self):
        with pytest.raises(ConfigError, match="go together"):
            WorkerApiClient(api_url=URL, client_id="worker")
        with pytest.raises(ConfigError, match="go together"):
            WorkerApiClient(api_url=URL, client_secret="secret")

    @pytest.mark.asyncio
    async def test_every_call_is_sent_with_no_token(self, httpx_mock: HTTPXMock):
        """No token is asked for: a request to /oauth/token would not be mocked."""
        workflow_id, activity_id = uuid4(), uuid4()
        files = f"{URL}/api/v1/workflows/{workflow_id}/activities/step/files"
        httpx_mock.add_response(
            url=f"{URL}/api/v1/workers/poll", json={"activities": [], "count": 0}
        )
        for action in ("heartbeat", "complete", "fail"):
            httpx_mock.add_response(
                url=f"{URL}/api/v1/activities/{activity_id}/{action}"
            )
        httpx_mock.add_response(method="POST", url=f"{files}/out.txt", json={"size": 4})
        httpx_mock.add_response(method="GET", url=f"{files}/in.txt", content=b"data")

        async def chunks():
            yield b"data"

        client = WorkerApiClient(api_url=URL)
        try:
            assert await client.poll_activities("test", "worker_1", 10) == []
            await client.heartbeat(activity_id, "worker_1")
            await client.complete_activity(activity_id, "worker_1", {"result": 1})
            await client.fail_activity(activity_id, "worker_1", "E", "failed")
            uploaded = await client.upload_file(
                workflow_id, "step", "out.txt", chunks(), content_type="text/plain"
            )
            downloaded = [
                chunk
                async for chunk in client.download_file(workflow_id, "step", "in.txt")
            ]
        finally:
            await client.close()

        assert uploaded.size == 4
        assert b"".join(downloaded) == b"data"
        requests = httpx_mock.get_requests()
        assert len(requests) == 6
        for request in requests:
            assert "authorization" not in request.headers
            assert "oauth/token" not in str(request.url)
        upload = next(r for r in requests if r.url.path.endswith("out.txt"))
        assert upload.headers["content-type"] == "text/plain"

    @pytest.mark.asyncio
    async def test_a_401_says_which_variables_to_set(self, httpx_mock: HTTPXMock):
        workflow_id = uuid4()
        file_url = f"{URL}/api/v1/workflows/{workflow_id}/activities/step/files/f.txt"
        httpx_mock.add_response(url=f"{URL}/api/v1/workers/poll", status_code=401)
        httpx_mock.add_response(method="POST", url=file_url, status_code=401)
        httpx_mock.add_response(method="GET", url=file_url, status_code=401)

        async def chunks():
            yield b"data"

        client = WorkerApiClient(api_url=URL)
        try:
            with pytest.raises(AuthenticationError) as raised:
                await client.poll_activities("test", "worker_1", 10)
            with pytest.raises(AuthenticationError, match="has no credentials"):
                await client.upload_file(workflow_id, "step", "f.txt", chunks())
            with pytest.raises(AuthenticationError, match="has no credentials"):
                async for _ in client.download_file(workflow_id, "step", "f.txt"):
                    pass
        finally:
            await client.close()

        message = str(raised.value)
        assert message == NO_CREDENTIALS_MESSAGE
        assert "KRUXIAFLOW_CLIENT_ID" in message
        assert "KRUXIAFLOW_CLIENT_SECRET" in message
        # One request each: with no credentials there is no new token to try
        assert len(httpx_mock.get_requests()) == 3

    @pytest.mark.asyncio
    async def test_with_credentials_a_second_401_on_a_download_is_an_error(
        self, httpx_mock: HTTPXMock
    ):
        workflow_id = uuid4()
        file_url = f"{URL}/api/v1/workflows/{workflow_id}/activities/step/files/f.txt"
        httpx_mock.add_response(
            method="POST",
            url=f"{URL}/api/v1/oauth/token",
            json={"access_token": "token"},
            is_reusable=True,
        )
        httpx_mock.add_response(
            method="GET", url=file_url, status_code=401, is_reusable=True
        )

        client = WorkerApiClient(api_url=URL, client_id="worker", client_secret="s")
        try:
            with pytest.raises(httpx.HTTPStatusError):
                async for _ in client.download_file(workflow_id, "step", "f.txt"):
                    pass
        finally:
            await client.close()

        downloads = [r for r in httpx_mock.get_requests() if r.method == "GET"]
        assert len(downloads) == 2
        assert all(r.headers["authorization"] == "Bearer token" for r in downloads)


class TestWorker:
    @pytest.mark.asyncio
    async def test_the_manager_says_it_sends_no_token(self, caplog, httpx_mock):
        httpx_mock.add_response(
            url=f"{URL}/api/v1/workers/poll",
            json={"activities": [], "count": 0},
            is_reusable=True,
            is_optional=True,
        )
        manager = WorkerManager(config(poll_interval=0.01), ActivityRegistry())

        with caplog.at_level(logging.INFO, logger="kruxiaflow.worker.manager"):
            await manager.start()
            await manager.stop()

        assert "No client credentials are set" in caplog.text
        assert "--insecure-dev" in caplog.text

    @pytest.mark.asyncio
    async def test_the_manager_says_nothing_of_it_with_credentials(
        self, caplog, httpx_mock
    ):
        httpx_mock.add_response(
            url=f"{URL}/api/v1/oauth/token",
            json={"access_token": "token"},
            is_optional=True,
        )
        httpx_mock.add_response(
            url=f"{URL}/api/v1/workers/poll",
            json={"activities": [], "count": 0},
            is_reusable=True,
            is_optional=True,
        )
        settings = config(client_id="worker", client_secret="s", poll_interval=0.01)
        manager = WorkerManager(settings, ActivityRegistry())

        with caplog.at_level(logging.INFO, logger="kruxiaflow.worker.manager"):
            await manager.start()
            await manager.stop()

        assert "No client credentials" not in caplog.text

    @pytest.mark.asyncio
    async def test_the_poller_logs_the_reason_for_a_401(self, caplog, httpx_mock):
        httpx_mock.add_response(
            url=f"{URL}/api/v1/workers/poll", status_code=401, is_reusable=True
        )
        client = WorkerApiClient(api_url=URL)
        poller = WorkerPoller(config(), client, ActivityRegistry())

        async def stop_after_the_error(_seconds: float) -> None:
            poller.shutdown()

        try:
            with (
                mock.patch(
                    "kruxiaflow.worker.poller.asyncio.sleep", stop_after_the_error
                ),
                caplog.at_level(logging.ERROR, logger="kruxiaflow.worker.poller"),
            ):
                await poller.run()
        finally:
            await client.close()

        assert "KRUXIAFLOW_CLIENT_ID and KRUXIAFLOW_CLIENT_SECRET" in caplog.text
