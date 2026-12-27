"""Worker configuration.

Mirrors Rust WorkerConfig struct for interface compatibility.
"""

from uuid import uuid4

from pydantic import AliasChoices, Field, HttpUrl, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ..types import WorkerSlug


def _default_worker_id() -> str:
    return f"worker_{uuid4().hex[:12]}"


class WorkerConfig(BaseSettings):
    """
    Worker configuration.

    Mirrors Rust WorkerConfig struct for interface compatibility.
    All field names match Rust exactly for future PyO3 migration.

    Uses Pydantic BaseSettings for automatic environment variable loading.
    Environment variables are prefixed with KRUXIAFLOW_.

    Required environment variables:
        KRUXIAFLOW_API_URL: API server base URL (e.g., "http://localhost:8080")

    Credentials, both or neither:
        KRUXIAFLOW_CLIENT_ID: OAuth client ID
        KRUXIAFLOW_CLIENT_SECRET: OAuth client secret

        A server that requires authentication needs both. With neither, the
        worker asks for no token and sends no Authorization header, as a
        server started with `kruxiaflow serve --insecure-dev` expects. One
        without the other is an error.

    Optional environment variables:
        KRUXIAFLOW_WORKER_ID: Worker unique identifier (default: auto-generated)
        KRUXIAFLOW_WORKER_POLL_MAX_ACTIVITIES: Max activities per poll (default: 10)
        KRUXIAFLOW_WORKER_POLL_INTERVAL: Poll interval in seconds (default: 0.1)
        KRUXIAFLOW_WORKER_MAX_ACTIVITIES: Max concurrent activities (default: 16)
        KRUXIAFLOW_WORKER_ACTIVITY_TIMEOUT: Activity timeout in seconds (default: 300)
        KRUXIAFLOW_WORKER_HEARTBEAT_INTERVAL: Heartbeat interval in seconds (default: 30)
    """

    model_config = SettingsConfigDict(
        env_prefix="KRUXIAFLOW_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    # API server base URL - required, validated as URL
    api_url: HttpUrl

    # Worker unique identifier
    worker_id: str = Field(default_factory=_default_worker_id)

    # Worker type (e.g., "py-std", "py-data") - defaults to "py-std",
    # can be overridden by KRUXIAFLOW_WORKER or WORKER_TYPE env var
    worker: WorkerSlug = "py-std"

    # Maximum activities to poll per request
    poll_max_activities: int = Field(
        default=10,
        ge=1,
        validation_alias=AliasChoices(
            "poll_max_activities",
            "KRUXIAFLOW_WORKER_POLL_MAX_ACTIVITIES",
        ),
    )

    # Polling interval when no work (seconds)
    poll_interval: float = Field(
        default=0.1,
        validation_alias=AliasChoices(
            "poll_interval",
            "KRUXIAFLOW_WORKER_POLL_INTERVAL",
        ),
    )

    # Maximum concurrent activities (semaphore limit)
    max_concurrent_activities: int = Field(
        default=16,
        ge=1,
        validation_alias=AliasChoices(
            "max_concurrent_activities",
            "KRUXIAFLOW_WORKER_MAX_ACTIVITIES",
        ),
    )

    # Default activity timeout (seconds)
    activity_timeout: float = Field(
        default=300.0,
        validation_alias=AliasChoices(
            "activity_timeout",
            "KRUXIAFLOW_WORKER_ACTIVITY_TIMEOUT",
        ),
    )

    # Heartbeat interval for long tasks (seconds)
    heartbeat_interval: float = Field(
        default=30.0,
        validation_alias=AliasChoices(
            "heartbeat_interval",
            "KRUXIAFLOW_WORKER_HEARTBEAT_INTERVAL",
        ),
    )

    # OAuth credentials: both, or neither (for an --insecure-dev server)
    client_id: str | None = None
    client_secret: str | None = None

    @field_validator("client_id", "client_secret", mode="before")
    @classmethod
    def _empty_is_not_set(cls, value: object) -> object:
        """An empty value is a variable that was not set (`VAR=` in a shell)."""
        return None if value == "" else value

    @model_validator(mode="after")
    def _credentials_are_both_or_neither(self) -> "WorkerConfig":
        if (self.client_id is None) != (self.client_secret is None):
            missing, given = (
                ("KRUXIAFLOW_CLIENT_SECRET", "KRUXIAFLOW_CLIENT_ID")
                if self.client_secret is None
                else ("KRUXIAFLOW_CLIENT_ID", "KRUXIAFLOW_CLIENT_SECRET")
            )
            raise ValueError(
                f"{given} is set and {missing} is not. Set both, for a server "
                "that requires authentication, or neither, for a server "
                "started with `kruxiaflow serve --insecure-dev`."
            )
        return self

    @property
    def has_credentials(self) -> bool:
        """Whether the worker authenticates: False sends no Authorization header."""
        return self.client_id is not None
