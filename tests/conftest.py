"""Fixtures for every test."""

import json
import socket
import threading

import pytest


@pytest.fixture(autouse=True)
def no_credentials_in_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """A test sees only the credentials it sets.

    The clients read these, so a shell that has them set (to run a worker,
    say) would otherwise change what the clients under test send.
    """
    for name in (
        "KRUXIAFLOW_TOKEN",
        "KRUXIAFLOW_CLIENT_ID",
        "KRUXIAFLOW_CLIENT_SECRET",
    ):
        monkeypatch.delenv(name, raising=False)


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
        # What a request with the new token is answered with
        self.answer: dict = {"workflow_id": "wf-1"}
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
                    status, answer = "200 OK", {"access_token": "fresh"}
                elif authorization == "Bearer fresh":
                    status, answer = "200 OK", self.answer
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
    """A server that closes a connection it has answered 401 on.

    It refuses every token but `fresh`, which is the one a sign-in gets.
    """
    server = ClosingServer()
    yield server
    server.close()
