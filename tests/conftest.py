"""Fixtures for every test."""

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
