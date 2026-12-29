"""The clients sign in with a client id and secret (#27).

A token lasts a day on the server's defaults, and a client given only a token
cannot get the next one. Given the client id and secret, it requests a token
on its first request, and again when the server refuses the one it has.
"""

import asyncio
import json
import socket
import threading

import httpx
import pytest
from pytest_httpx import HTTPXMock

from kruxiaflow import (
    AsyncKruxiaFlow,
    AuthenticationError,
    KruxiaFlow,
    KruxiaFlowError,
)
from kruxiaflow.client import _ClientCredentials

URL = "http://localhost:8080"
TOKEN_URL = f"{URL}/api/v1/oauth/token"
WORKFLOW_URL = f"{URL}/api/v1/workflows/wf-1"
CREDENTIALS = {"client_id": "my-client", "client_secret": "my-secret"}


def token(value: str) -> dict:
    """The server's answer to a sign-in."""
    return {"access_token": value, "token_type": "Bearer", "expires_in": 86400}


@pytest.fixture(params=["sync", "async"])
def get_workflows(request):
    """Make a client and call `get_workflow("wf-1")` on it, a number of times."""

    def sync_calls(times: int = 1, **client_args) -> list[dict]:
        with KruxiaFlow(api_url=URL, **client_args) as client:
            return [client.get_workflow("wf-1") for _ in range(times)]

    def async_calls(times: int = 1, **client_args) -> list[dict]:
        async def run() -> list[dict]:
            async with AsyncKruxiaFlow(api_url=URL, **client_args) as client:
                return [await client.get_workflow("wf-1") for _ in range(times)]

        return asyncio.run(run())

    return sync_calls if request.param == "sync" else async_calls


def sent(httpx_mock: HTTPXMock) -> list[tuple[str, str | None]]:
    """Each request sent: its path, and the `Authorization` header it carried."""
    return [
        (request.url.path, request.headers.get("Authorization"))
        for request in httpx_mock.get_requests()
    ]


def answer_and_note(
    httpx_mock: HTTPXMock, noted: list, url: str, status_code: int = 200, **answer
) -> None:
    """Add an answer that notes the request as it was when it arrived.

    A request that is sent again is the same object with a new header, so
    `sent()` shows only the header it had last.
    """

    def callback(request: httpx.Request) -> httpx.Response:
        noted.append((request.url.path, request.headers.get("Authorization")))
        return httpx.Response(status_code, **answer)

    httpx_mock.add_callback(callback, url=url)


class TestSigningIn:
    def test_the_first_request_signs_in(self, httpx_mock: HTTPXMock, get_workflows):
        httpx_mock.add_response(method="POST", url=TOKEN_URL, json=token("first"))
        httpx_mock.add_response(url=WORKFLOW_URL, json={"workflow_id": "wf-1"})

        assert get_workflows(**CREDENTIALS) == [{"workflow_id": "wf-1"}]

        assert sent(httpx_mock) == [
            ("/api/v1/oauth/token", None),
            ("/api/v1/workflows/wf-1", "Bearer first"),
        ]
        assert json.loads(httpx_mock.get_requests()[0].content) == {
            "grant_type": "client_credentials",
            "client_id": "my-client",
            "client_secret": "my-secret",
        }

    def test_the_token_is_kept_for_later_requests(
        self, httpx_mock: HTTPXMock, get_workflows
    ):
        httpx_mock.add_response(method="POST", url=TOKEN_URL, json=token("first"))
        httpx_mock.add_response(
            url=WORKFLOW_URL, json={"workflow_id": "wf-1"}, is_reusable=True
        )

        get_workflows(times=3, **CREDENTIALS)

        assert sent(httpx_mock) == [
            ("/api/v1/oauth/token", None),
            ("/api/v1/workflows/wf-1", "Bearer first"),
            ("/api/v1/workflows/wf-1", "Bearer first"),
            ("/api/v1/workflows/wf-1", "Bearer first"),
        ]

    def test_the_credentials_come_from_the_environment(
        self, httpx_mock: HTTPXMock, get_workflows, monkeypatch
    ):
        """From the variables the worker reads."""
        monkeypatch.setenv("KRUXIAFLOW_CLIENT_ID", "env-client")
        monkeypatch.setenv("KRUXIAFLOW_CLIENT_SECRET", "env-secret")
        httpx_mock.add_response(method="POST", url=TOKEN_URL, json=token("first"))
        httpx_mock.add_response(url=WORKFLOW_URL, json={"workflow_id": "wf-1"})

        get_workflows()

        body = json.loads(httpx_mock.get_requests()[0].content)
        assert (body["client_id"], body["client_secret"]) == (
            "env-client",
            "env-secret",
        )

    def test_the_sign_in_has_the_clients_timeout(
        self, httpx_mock: HTTPXMock, get_workflows
    ):
        """A request httpx did not build has no timeout unless it is given one."""
        httpx_mock.add_response(method="POST", url=TOKEN_URL, json=token("first"))
        httpx_mock.add_response(url=WORKFLOW_URL, json={"workflow_id": "wf-1"})

        get_workflows(timeout=7.0, **CREDENTIALS)

        sign_in = httpx_mock.get_requests()[0]
        assert sign_in.extensions["timeout"]["read"] == 7.0


class TestRenewing:
    def test_a_refused_token_is_renewed_and_the_request_sent_again(
        self, httpx_mock: HTTPXMock, get_workflows
    ):
        noted: list = []
        workflow = {"json": {"workflow_id": "wf-1"}}
        answer_and_note(httpx_mock, noted, TOKEN_URL, json=token("first"))
        answer_and_note(httpx_mock, noted, WORKFLOW_URL, **workflow)
        # The server no longer accepts the first token
        answer_and_note(httpx_mock, noted, WORKFLOW_URL, status_code=401)
        answer_and_note(httpx_mock, noted, TOKEN_URL, json=token("second"))
        answer_and_note(httpx_mock, noted, WORKFLOW_URL, **workflow)
        answer_and_note(httpx_mock, noted, WORKFLOW_URL, **workflow)

        assert get_workflows(times=3, **CREDENTIALS) == [{"workflow_id": "wf-1"}] * 3

        assert noted == [
            ("/api/v1/oauth/token", None),
            ("/api/v1/workflows/wf-1", "Bearer first"),
            ("/api/v1/workflows/wf-1", "Bearer first"),
            ("/api/v1/oauth/token", None),
            ("/api/v1/workflows/wf-1", "Bearer second"),
            ("/api/v1/workflows/wf-1", "Bearer second"),
        ]

    def test_a_request_with_a_body_is_sent_again_whole(self, httpx_mock: HTTPXMock):
        httpx_mock.add_response(method="POST", url=TOKEN_URL, json=token("first"))
        httpx_mock.add_response(url=f"{URL}/api/v1/workflows", status_code=401)
        httpx_mock.add_response(method="POST", url=TOKEN_URL, json=token("second"))
        httpx_mock.add_response(
            url=f"{URL}/api/v1/workflows", json={"workflow_id": "wf-1"}
        )

        with KruxiaFlow(api_url=URL, **CREDENTIALS) as client:
            client.start_workflow("greet", inputs={"name": "Ada"})

        refused, _, again = httpx_mock.get_requests()[1:]
        assert json.loads(again.content) == json.loads(refused.content)
        assert json.loads(again.content)["input"] == {"name": "Ada"}

    def test_a_second_refusal_is_an_authentication_error(
        self, httpx_mock: HTTPXMock, get_workflows
    ):
        """One new token, one more try: no loop."""
        httpx_mock.add_response(method="POST", url=TOKEN_URL, json=token("first"))
        httpx_mock.add_response(url=WORKFLOW_URL, status_code=401)
        httpx_mock.add_response(method="POST", url=TOKEN_URL, json=token("second"))
        httpx_mock.add_response(url=WORKFLOW_URL, status_code=401)

        with pytest.raises(AuthenticationError, match="Authentication failed"):
            get_workflows(**CREDENTIALS)

        assert len(httpx_mock.get_requests()) == 4

    def test_a_token_another_request_renewed_is_used_as_it_is(self):
        """Two requests refused at once: the second does not sign in again."""
        auth = _ClientCredentials(URL, "my-client", "my-secret", token="old")
        flow = auth.sync_auth_flow(httpx.Request("GET", WORKFLOW_URL))
        assert next(flow).headers["Authorization"] == "Bearer old"

        # Another request was refused first, and has signed in
        auth._token = "renewed"
        again = flow.send(httpx.Response(401))

        assert again.url == WORKFLOW_URL
        assert again.headers["Authorization"] == "Bearer renewed"

    def test_the_async_flow_uses_a_renewed_token_as_it_is_too(self):
        async def run() -> httpx.Request:
            auth = _ClientCredentials(URL, "my-client", "my-secret", token="old")
            flow = auth.async_auth_flow(httpx.Request("GET", WORKFLOW_URL))
            await flow.__anext__()
            auth._token = "renewed"
            again = await flow.asend(httpx.Response(401))
            await flow.aclose()
            return again

        again = asyncio.run(run())

        assert again.url == WORKFLOW_URL
        assert again.headers["Authorization"] == "Bearer renewed"


class ClosingServer:
    """A server that closes a connection it has answered 401 on, without
    saying so in the answer.

    The Kruxia Flow server does this when it refuses a request before the
    request's body has arrived. The client still holds the connection as one
    it can use, and a request sent on it gets no answer.

    Here the connection is closed when the next request arrives, wherever it
    arrives, so that every run has the same order of events.
    """

    def __init__(self):
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{self._listener.getsockname()[1]}"
        self.requests: list[tuple[str, str | None]] = []
        self._refused: list[socket.socket] = []
        self._lock = threading.Lock()
        threading.Thread(target=self._accept, daemon=True).start()

    def close(self) -> None:
        self._listener.close()

    def _accept(self) -> None:
        while True:
            try:
                connection, _ = self._listener.accept()
            except OSError:
                return
            threading.Thread(
                target=self._serve, args=(connection,), daemon=True
            ).start()

    def _serve(self, connection: socket.socket) -> None:
        with connection, connection.makefile("rb") as reader:
            while request_line := reader.readline():
                headers = {}
                for line in iter(reader.readline, b"\r\n"):
                    name, _, value = line.decode().partition(":")
                    headers[name.strip().lower()] = value.strip()
                reader.read(int(headers.get("content-length", 0)))
                path = request_line.split()[1].decode()
                authorization = headers.get("authorization")

                with self._lock:
                    self.requests.append((path, authorization))
                    refused, self._refused = self._refused, []
                for other in refused:
                    other.shutdown(socket.SHUT_RDWR)
                if connection in refused:
                    return

                if path == "/api/v1/oauth/token":
                    status, answer = "200 OK", token("fresh")
                elif authorization == "Bearer fresh":
                    status, answer = "200 OK", {"workflow_id": "wf-1"}
                else:
                    status, answer = "401 Unauthorized", {}
                    with self._lock:
                        self._refused.append(connection)
                body = json.dumps(answer).encode()
                connection.sendall(
                    f"HTTP/1.1 {status}\r\nContent-Type: application/json\r\n"
                    f"Content-Length: {len(body)}\r\n\r\n".encode()
                    + body
                )


@pytest.fixture
def closing_server():
    server = ClosingServer()
    yield server
    server.close()


class TestAConnectionTheServerClosed:
    """The server may close the connection it answered 401 on. The sign-in
    that follows is sent on a connection of its own, so it is answered."""

    EXPECTED = (
        ("/api/v1/workflows/wf-1", "Bearer stale"),
        ("/api/v1/oauth/token", None),
        ("/api/v1/workflows/wf-1", "Bearer fresh"),
    )

    def test_the_sync_client_signs_in_and_is_answered(self, closing_server):
        with KruxiaFlow(
            api_url=closing_server.url, api_token="stale", **CREDENTIALS
        ) as client:
            assert client.get_workflow("wf-1") == {"workflow_id": "wf-1"}

        assert tuple(closing_server.requests) == self.EXPECTED

    def test_the_async_client_signs_in_and_is_answered(self, closing_server):
        async def run() -> dict:
            async with AsyncKruxiaFlow(
                api_url=closing_server.url, api_token="stale", **CREDENTIALS
            ) as client:
                return await client.get_workflow("wf-1")

        assert asyncio.run(run()) == {"workflow_id": "wf-1"}
        assert tuple(closing_server.requests) == self.EXPECTED


class TestATokenAndCredentials:
    """Given both, the token is sent first, and the client signs in when the
    server refuses it."""

    def test_the_token_is_sent_first(self, httpx_mock: HTTPXMock, get_workflows):
        httpx_mock.add_response(url=WORKFLOW_URL, json={"workflow_id": "wf-1"})

        get_workflows(api_token="given", **CREDENTIALS)

        assert sent(httpx_mock) == [("/api/v1/workflows/wf-1", "Bearer given")]

    def test_the_client_signs_in_when_the_token_is_refused(
        self, httpx_mock: HTTPXMock, get_workflows
    ):
        noted: list = []
        answer_and_note(httpx_mock, noted, WORKFLOW_URL, status_code=401)
        answer_and_note(httpx_mock, noted, TOKEN_URL, json=token("new"))
        answer_and_note(httpx_mock, noted, WORKFLOW_URL, json={"workflow_id": "wf-1"})

        assert get_workflows(api_token="stale", **CREDENTIALS) == [
            {"workflow_id": "wf-1"}
        ]

        assert noted == [
            ("/api/v1/workflows/wf-1", "Bearer stale"),
            ("/api/v1/oauth/token", None),
            ("/api/v1/workflows/wf-1", "Bearer new"),
        ]

    def test_a_token_alone_is_not_renewed(self, httpx_mock: HTTPXMock, get_workflows):
        httpx_mock.add_response(url=WORKFLOW_URL, status_code=401)

        with pytest.raises(AuthenticationError):
            get_workflows(api_token="stale")

        assert sent(httpx_mock) == [("/api/v1/workflows/wf-1", "Bearer stale")]


class TestRefusedCredentials:
    def test_refused_credentials_say_so(self, httpx_mock: HTTPXMock, get_workflows):
        # As the server answers a secret it does not know (0.16.1)
        httpx_mock.add_response(
            method="POST",
            url=TOKEN_URL,
            status_code=401,
            json={
                "error": {
                    "code": "UNAUTHORIZED",
                    "message": "Unauthorized: Invalid client credentials",
                }
            },
        )

        with pytest.raises(AuthenticationError) as raised:
            get_workflows(**CREDENTIALS)

        message = str(raised.value)
        assert "the server refused the client credentials" in message
        assert "client id 'my-client'" in message
        assert message.endswith(": Unauthorized: Invalid client credentials")
        assert "my-secret" not in message
        # The request itself was never sent
        assert sent(httpx_mock) == [("/api/v1/oauth/token", None)]

    def test_refused_credentials_without_a_reason(
        self, httpx_mock: HTTPXMock, get_workflows
    ):
        httpx_mock.add_response(method="POST", url=TOKEN_URL, status_code=400)

        with pytest.raises(AuthenticationError) as raised:
            get_workflows(**CREDENTIALS)

        assert str(raised.value).endswith("(client id 'my-client')")

    def test_a_server_error_at_sign_in_is_not_an_authentication_error(
        self, httpx_mock: HTTPXMock, get_workflows
    ):
        httpx_mock.add_response(
            method="POST", url=TOKEN_URL, status_code=503, text="starting"
        )

        with pytest.raises(KruxiaFlowError, match="503 - starting") as raised:
            get_workflows(**CREDENTIALS)

        assert not isinstance(raised.value, AuthenticationError)

    def test_an_answer_with_no_token_is_an_error(
        self, httpx_mock: HTTPXMock, get_workflows
    ):
        httpx_mock.add_response(method="POST", url=TOKEN_URL, json={"token": "x"})

        with pytest.raises(KruxiaFlowError, match="no access_token"):
            get_workflows(**CREDENTIALS)

    def test_a_server_that_cannot_be_reached_is_a_request_error(
        self, httpx_mock: HTTPXMock, get_workflows
    ):
        httpx_mock.add_exception(httpx.ConnectError("refused"), url=TOKEN_URL)

        with pytest.raises(KruxiaFlowError, match="Request failed: refused"):
            get_workflows(**CREDENTIALS)


@pytest.mark.parametrize("client_class", [KruxiaFlow, AsyncKruxiaFlow])
class TestOnlyOneOfTheTwo:
    """An id without a secret, or a secret without an id, is an error when the
    client is made: it could not sign in."""

    def test_an_id_without_a_secret(self, client_class):
        with pytest.raises(ValueError, match="client_secret is not") as raised:
            client_class(api_url=URL, client_id="my-client")
        assert "KRUXIAFLOW_CLIENT_SECRET" in str(raised.value)

    def test_a_secret_without_an_id(self, client_class):
        with pytest.raises(ValueError, match="client_id is not") as raised:
            client_class(api_url=URL, client_secret="my-secret")
        assert "KRUXIAFLOW_CLIENT_ID" in str(raised.value)

    def test_an_id_in_the_environment_without_a_secret(self, client_class, monkeypatch):
        monkeypatch.setenv("KRUXIAFLOW_CLIENT_ID", "env-client")
        with pytest.raises(ValueError, match="client_secret is not"):
            client_class(api_url=URL)

    def test_a_token_does_not_excuse_it(self, client_class):
        with pytest.raises(ValueError, match="client_secret is not"):
            client_class(api_url=URL, api_token="token", client_id="my-client")

    def test_one_from_each_place_is_both(self, client_class, monkeypatch):
        monkeypatch.setenv("KRUXIAFLOW_CLIENT_SECRET", "env-secret")
        client_class(api_url=URL, client_id="my-client")
