"""API client for Kruxia Flow server."""

import os
from typing import Any

import httpx

from .models import Workflow

_NO_TOKEN_MESSAGE = (
    "Authentication failed: no API token was set. Pass api_token or set the "
    "KRUXIAFLOW_TOKEN environment variable."
)


def _resolve_token(api_token: str | None) -> str | None:
    """Return the bearer token to send, or None to send no Authorization header.

    A ``"${VAR}"`` reference is replaced by that variable's value; if the
    variable is unset, raise ``ValueError``, since a token was clearly intended.
    """
    token = api_token or os.environ.get("KRUXIAFLOW_TOKEN", "")
    if token.startswith("${") and token.endswith("}"):
        env_var = token[2:-1]
        token = os.environ.get(env_var, "")
        if not token:
            raise ValueError(f"Environment variable {env_var} is not set")
    return token or None


def _raise_no_token(response: httpx.Response) -> None:
    """Response hook for a client with no token: explain a 401."""
    if response.status_code == 401:
        raise AuthenticationError(_NO_TOKEN_MESSAGE)


async def _araise_no_token(response: httpx.Response) -> None:
    """Async response hook for a client with no token: explain a 401."""
    _raise_no_token(response)


class KruxiaFlowError(Exception):
    """Base exception for Kruxia Flow client errors."""


class AuthenticationError(KruxiaFlowError):
    """Authentication failed."""


class DeploymentError(KruxiaFlowError):
    """Workflow deployment failed."""


class WorkflowNotFoundError(KruxiaFlowError):
    """Workflow not found."""


class WorkflowAlreadyEndedError(KruxiaFlowError):
    """The workflow has already completed or failed, so it cannot be cancelled."""


class DuplicateWorkflowError(KruxiaFlowError):
    """A workflow was already started with this `unique_key`."""


# The server's routes. Both clients build their requests from the functions
# below, so the sync and the async client cannot come to disagree about them.
_DEFINITIONS = "/api/v1/workflow_definitions"
_WORKFLOWS = "/api/v1/workflows"


def _server_message(response: httpx.Response) -> str | None:
    """What the server says went wrong, or None if it did not say.

    The server answers an error with
    `{"error": {"code", "message", "details": {"field_errors": {field: [...]}}}}`.
    Field errors are the specific part, so they are given with the message.
    """
    try:
        error = response.json()["error"]
    except (ValueError, KeyError, TypeError):
        return None
    if not isinstance(error, dict):
        return None
    message = error.get("message")
    message = message if isinstance(message, str) and message else None
    details = error.get("details")
    fields = details.get("field_errors") if isinstance(details, dict) else None
    specifics = [
        f"{field}: {problem}"
        for field, problems in (fields.items() if isinstance(fields, dict) else [])
        for problem in (problems if isinstance(problems, list) else [problems])
    ]
    if specifics:
        return f"{message or 'Validation failed'}: " + "; ".join(specifics)
    return message


def _error_text(response: httpx.Response) -> str:
    """The server's message, or failing that the body it sent."""
    return _server_message(response) or response.text


def _conflict_message(response: httpx.Response, workflow_id: str) -> str:
    """The server's reason for a 409, or a plain one if it gave none."""
    return _server_message(response) or (
        f"Workflow '{workflow_id}' has already completed or failed and "
        "cannot be cancelled"
    )


def _deploy_request(workflow: Workflow) -> dict[str, Any]:
    """The request that deploys a definition: the YAML that `to_yaml()` writes."""
    return {
        "url": _DEFINITIONS,
        "content": workflow.to_yaml(),
        "headers": {"Content-Type": "application/yaml"},
    }


def _deploy_error(error: httpx.HTTPStatusError) -> KruxiaFlowError:
    response = error.response
    if response.status_code == 401:
        return AuthenticationError("Authentication failed")
    return DeploymentError(
        f"Deployment failed: {response.status_code} - {_error_text(response)}"
    )


def _start_request(
    workflow_name: str,
    inputs: dict[str, Any] | None,
    version: str | None,
    unique_key: str | None,
) -> dict[str, Any]:
    """The request that starts a workflow from a deployed definition."""
    # The server requires `input`, and requires it to be an object
    body: dict[str, Any] = {"definition_name": workflow_name, "input": inputs or {}}
    if version:
        body["version"] = version
    if unique_key:
        body["unique_key"] = unique_key
    return {"url": _WORKFLOWS, "json": body}


def _start_error(error: httpx.HTTPStatusError, workflow_name: str) -> KruxiaFlowError:
    response = error.response
    if response.status_code == 401:
        return AuthenticationError("Authentication failed")
    if response.status_code == 404:
        return WorkflowNotFoundError(
            _server_message(response)
            or f"Workflow definition '{workflow_name}' not found"
        )
    if response.status_code == 409:
        return DuplicateWorkflowError(
            _server_message(response)
            or "A workflow was already started with this unique_key"
        )
    return KruxiaFlowError(
        f"Failed to start workflow: {response.status_code} - {_error_text(response)}"
    )


class KruxiaFlow:
    """API client for Kruxia Flow server.

    Provides methods for deploying workflows, checking status, and managing
    workflow execution.

    Example:
        client = KruxiaFlow(
            api_url="http://localhost:8080",
            api_token=os.environ["KRUXIAFLOW_TOKEN"]
        )

        # Deploy a workflow definition
        result = client.deploy(workflow)
        print(f"Deployed: {result['name']} {result['version']}")

        # Start it, and check its status
        instance = client.start_workflow(workflow.name, inputs={"user_id": "123"})
        status = client.get_workflow(instance["workflow_id"])
    """

    def __init__(
        self,
        api_url: str | None = None,
        api_token: str | None = None,
        *,
        timeout: float = 30.0,
    ):
        """Create a new Kruxia Flow client.

        Args:
            api_url: Base URL for the API server (default: KRUXIAFLOW_API_URL env var)
            api_token: Bearer token for authentication (default: KRUXIAFLOW_TOKEN
                env var). Optional: with no token, no Authorization header is
                sent, as for a server started with ``kruxiaflow serve
                --insecure-dev``. A ``"${VAR}"`` value is read from that
                environment variable.
            timeout: Request timeout in seconds (default: 30.0)

        Raises:
            ValueError: If api_url is not provided and not in environment, or
                api_token is a ``"${VAR}"`` reference to an unset variable
        """
        self._api_url = (api_url or os.environ.get("KRUXIAFLOW_API_URL", "")).rstrip(
            "/"
        )
        if not self._api_url:
            raise ValueError(
                "api_url is required. Pass it directly or set KRUXIAFLOW_API_URL environment variable."
            )
        self._api_token = _resolve_token(api_token)

        # No token: send no Authorization header, and explain a 401 if one comes.
        self._client = httpx.Client(
            base_url=self._api_url,
            headers=(
                {"Authorization": f"Bearer {self._api_token}"}
                if self._api_token
                else None
            ),
            event_hooks=None if self._api_token else {"response": [_raise_no_token]},
            timeout=timeout,
        )

    def deploy(self, workflow: Workflow) -> dict[str, Any]:
        """Deploy a workflow definition to the server.

        The definition is sent as the YAML that `workflow.to_yaml()` writes.
        The server checks it and gives it a version. Deploying a definition
        that is the same as the latest one makes no new version.

        Args:
            workflow: Workflow to deploy

        Returns:
            The server's answer: the definition's `name`, its `version` and
            `created_at`, and `unchanged: True` when no new version was made

        Raises:
            DeploymentError: If the server refuses the definition (its reasons
                are in the message) or cannot be reached
            AuthenticationError: If the token is not accepted
        """
        try:
            response = self._client.post(**_deploy_request(workflow))
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as e:
            raise _deploy_error(e) from e
        except httpx.RequestError as e:
            raise DeploymentError(f"Request failed: {e}") from e

    def start_workflow(
        self,
        workflow_name: str,
        *,
        inputs: dict[str, Any] | None = None,
        version: str | None = None,
        unique_key: str | None = None,
    ) -> dict[str, Any]:
        """Start a workflow from a deployed definition.

        Args:
            workflow_name: Name of the workflow definition to start
            inputs: The workflow's inputs, read in the definition as
                `Input("name")`
            version: A version of the definition (default: the latest)
            unique_key: A key that makes the start happen once: a second
                start with the same key is refused

        Returns:
            The server's answer: `workflow_id`, `definition_name`,
            `definition_version`, `status` and `created_at`

        Raises:
            WorkflowNotFoundError: If no definition of that name (or that
                version of it) is deployed
            DuplicateWorkflowError: If a workflow was already started with
                this `unique_key`
            AuthenticationError: If the token is not accepted
            KruxiaFlowError: If starting fails for another reason
        """
        try:
            response = self._client.post(
                **_start_request(workflow_name, inputs, version, unique_key)
            )
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as e:
            raise _start_error(e, workflow_name) from e
        except httpx.RequestError as e:
            raise KruxiaFlowError(f"Request failed: {e}") from e

    def get_workflow(self, workflow_id: str) -> dict[str, Any]:
        """Get workflow execution status.

        Args:
            workflow_id: Unique workflow execution ID

        Returns:
            Workflow status including state and activity statuses

        Raises:
            WorkflowNotFoundError: If workflow not found
            KruxiaFlowError: If request fails
        """
        try:
            response = self._client.get(f"/api/v1/workflows/{workflow_id}")
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 401:
                raise AuthenticationError("Authentication failed") from e
            if e.response.status_code == 404:
                raise WorkflowNotFoundError(
                    f"Workflow '{workflow_id}' not found"
                ) from e
            raise KruxiaFlowError(
                f"Failed to get workflow: {e.response.status_code} - {e.response.text}"
            ) from e
        except httpx.RequestError as e:
            raise KruxiaFlowError(f"Request failed: {e}") from e

    def get_workflow_output(self, workflow_id: str) -> dict[str, Any]:
        """Get workflow output.

        Returns all activity outputs for a completed workflow.

        Args:
            workflow_id: Unique workflow execution ID

        Returns:
            Dictionary of activity outputs

        Raises:
            WorkflowNotFoundError: If workflow not found
            KruxiaFlowError: If request fails
        """
        try:
            response = self._client.get(f"/api/v1/workflows/{workflow_id}/output")
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 401:
                raise AuthenticationError("Authentication failed") from e
            if e.response.status_code == 404:
                raise WorkflowNotFoundError(
                    f"Workflow '{workflow_id}' not found"
                ) from e
            raise KruxiaFlowError(
                f"Failed to get workflow output: {e.response.status_code} - {e.response.text}"
            ) from e
        except httpx.RequestError as e:
            raise KruxiaFlowError(f"Request failed: {e}") from e

    def cancel_workflow(self, workflow_id: str) -> None:
        """Cancel a workflow that has not ended.

        Needs a Kruxia Flow server at 0.13.0 or later; an earlier server has
        no cancel operation and answers 404, which is reported as
        `WorkflowNotFoundError`.

        The request is accepted and applied in order with the workflow's other
        events, normally within milliseconds: read the status with
        `get_workflow` to see `cancelled`. Nothing more is scheduled for the
        workflow. Activities a worker is already running are not interrupted;
        they finish and are recorded. Cancelling a workflow that is already
        cancelled is not an error.

        Args:
            workflow_id: Unique workflow execution ID

        Raises:
            WorkflowNotFoundError: If workflow not found
            WorkflowAlreadyEndedError: If the workflow has already completed
                or failed. A workflow that ends before the request is applied
                keeps the status it ended with
            KruxiaFlowError: If cancellation fails
        """
        try:
            response = self._client.post(f"/api/v1/workflows/{workflow_id}/cancel")
            response.raise_for_status()
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 401:
                raise AuthenticationError("Authentication failed") from e
            if e.response.status_code == 404:
                raise WorkflowNotFoundError(
                    f"Workflow '{workflow_id}' not found"
                ) from e
            if e.response.status_code == 409:
                raise WorkflowAlreadyEndedError(
                    _conflict_message(e.response, workflow_id)
                ) from e
            raise KruxiaFlowError(
                f"Failed to cancel workflow: {e.response.status_code} - {e.response.text}"
            ) from e
        except httpx.RequestError as e:
            raise KruxiaFlowError(f"Request failed: {e}") from e

    def get_activity_output(
        self, workflow_id: str, activity_key: str
    ) -> dict[str, Any]:
        """Get output for a specific activity.

        Args:
            workflow_id: Unique workflow execution ID
            activity_key: Activity key within the workflow

        Returns:
            Activity output data

        Raises:
            WorkflowNotFoundError: If workflow or activity not found
            KruxiaFlowError: If request fails
        """
        try:
            response = self._client.get(
                f"/api/v1/workflows/{workflow_id}/activities/{activity_key}/output"
            )
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 401:
                raise AuthenticationError("Authentication failed") from e
            if e.response.status_code == 404:
                raise WorkflowNotFoundError(
                    f"Workflow '{workflow_id}' or activity '{activity_key}' not found"
                ) from e
            raise KruxiaFlowError(
                f"Failed to get activity output: {e.response.status_code} - {e.response.text}"
            ) from e
        except httpx.RequestError as e:
            raise KruxiaFlowError(f"Request failed: {e}") from e

    def close(self) -> None:
        """Close the client connection."""
        self._client.close()

    def __enter__(self) -> "KruxiaFlow":
        """Context manager entry."""
        return self

    def __exit__(self, *args: object) -> None:
        """Context manager exit."""
        self.close()


class AsyncKruxiaFlow:
    """Async API client for Kruxia Flow server.

    Provides async methods for deploying workflows, checking status, and managing
    workflow execution.

    Example:
        async with AsyncKruxiaFlow(
            api_url="http://localhost:8080",
            api_token=os.environ["KRUXIAFLOW_TOKEN"]
        ) as client:
            result = await client.deploy(workflow)
    """

    def __init__(
        self,
        api_url: str | None = None,
        api_token: str | None = None,
        *,
        timeout: float = 30.0,
    ):
        """Create a new async Kruxia Flow client.

        Args:
            api_url: Base URL for the API server (default: KRUXIAFLOW_API_URL env var)
            api_token: Bearer token for authentication (default: KRUXIAFLOW_TOKEN
                env var). Optional: with no token, no Authorization header is
                sent, as for a server started with ``kruxiaflow serve
                --insecure-dev``. A ``"${VAR}"`` value is read from that
                environment variable.
            timeout: Request timeout in seconds (default: 30.0)

        Raises:
            ValueError: If api_url is not provided and not in environment, or
                api_token is a ``"${VAR}"`` reference to an unset variable
        """
        self._api_url = (api_url or os.environ.get("KRUXIAFLOW_API_URL", "")).rstrip(
            "/"
        )
        if not self._api_url:
            raise ValueError(
                "api_url is required. Pass it directly or set KRUXIAFLOW_API_URL environment variable."
            )
        self._api_token = _resolve_token(api_token)

        # No token: send no Authorization header, and explain a 401 if one comes.
        self._client = httpx.AsyncClient(
            base_url=self._api_url,
            headers=(
                {"Authorization": f"Bearer {self._api_token}"}
                if self._api_token
                else None
            ),
            event_hooks=None if self._api_token else {"response": [_araise_no_token]},
            timeout=timeout,
        )

    async def deploy(self, workflow: Workflow) -> dict[str, Any]:
        """Deploy a workflow definition to the server.

        The definition is sent as the YAML that `workflow.to_yaml()` writes.
        The server checks it and gives it a version. Deploying a definition
        that is the same as the latest one makes no new version.

        Args:
            workflow: Workflow to deploy

        Returns:
            The server's answer: the definition's `name`, its `version` and
            `created_at`, and `unchanged: True` when no new version was made

        Raises:
            DeploymentError: If the server refuses the definition (its reasons
                are in the message) or cannot be reached
            AuthenticationError: If the token is not accepted
        """
        try:
            response = await self._client.post(**_deploy_request(workflow))
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as e:
            raise _deploy_error(e) from e
        except httpx.RequestError as e:
            raise DeploymentError(f"Request failed: {e}") from e

    async def get_workflow(self, workflow_id: str) -> dict[str, Any]:
        """Get workflow execution status.

        Args:
            workflow_id: Unique workflow execution ID

        Returns:
            Workflow status including state and activity statuses
        """
        try:
            response = await self._client.get(f"/api/v1/workflows/{workflow_id}")
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 401:
                raise AuthenticationError("Authentication failed") from e
            if e.response.status_code == 404:
                raise WorkflowNotFoundError(
                    f"Workflow '{workflow_id}' not found"
                ) from e
            raise KruxiaFlowError(
                f"Failed to get workflow: {e.response.status_code} - {e.response.text}"
            ) from e
        except httpx.RequestError as e:
            raise KruxiaFlowError(f"Request failed: {e}") from e

    async def start_workflow(
        self,
        workflow_name: str,
        *,
        inputs: dict[str, Any] | None = None,
        version: str | None = None,
        unique_key: str | None = None,
    ) -> dict[str, Any]:
        """Start a workflow from a deployed definition.

        Args:
            workflow_name: Name of the workflow definition to start
            inputs: The workflow's inputs, read in the definition as
                `Input("name")`
            version: A version of the definition (default: the latest)
            unique_key: A key that makes the start happen once: a second
                start with the same key is refused

        Returns:
            The server's answer: `workflow_id`, `definition_name`,
            `definition_version`, `status` and `created_at`

        Raises:
            WorkflowNotFoundError: If no definition of that name (or that
                version of it) is deployed
            DuplicateWorkflowError: If a workflow was already started with
                this `unique_key`
            AuthenticationError: If the token is not accepted
            KruxiaFlowError: If starting fails for another reason
        """
        try:
            response = await self._client.post(
                **_start_request(workflow_name, inputs, version, unique_key)
            )
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as e:
            raise _start_error(e, workflow_name) from e
        except httpx.RequestError as e:
            raise KruxiaFlowError(f"Request failed: {e}") from e

    async def get_workflow_output(self, workflow_id: str) -> dict[str, Any]:
        """Get workflow output.

        Returns all activity outputs for a completed workflow.

        Args:
            workflow_id: Unique workflow execution ID

        Returns:
            Dictionary of activity outputs
        """
        try:
            response = await self._client.get(f"/api/v1/workflows/{workflow_id}/output")
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 401:
                raise AuthenticationError("Authentication failed") from e
            if e.response.status_code == 404:
                raise WorkflowNotFoundError(
                    f"Workflow '{workflow_id}' not found"
                ) from e
            raise KruxiaFlowError(
                f"Failed to get workflow output: {e.response.status_code} - {e.response.text}"
            ) from e
        except httpx.RequestError as e:
            raise KruxiaFlowError(f"Request failed: {e}") from e

    async def get_activity_output(
        self, workflow_id: str, activity_key: str
    ) -> dict[str, Any]:
        """Get output for a specific activity.

        Args:
            workflow_id: Unique workflow execution ID
            activity_key: Activity key within the workflow

        Returns:
            Activity output data
        """
        try:
            response = await self._client.get(
                f"/api/v1/workflows/{workflow_id}/activities/{activity_key}/output"
            )
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 401:
                raise AuthenticationError("Authentication failed") from e
            if e.response.status_code == 404:
                raise WorkflowNotFoundError(
                    f"Workflow '{workflow_id}' or activity '{activity_key}' not found"
                ) from e
            raise KruxiaFlowError(
                f"Failed to get activity output: {e.response.status_code} - {e.response.text}"
            ) from e
        except httpx.RequestError as e:
            raise KruxiaFlowError(f"Request failed: {e}") from e

    async def cancel_workflow(self, workflow_id: str) -> None:
        """Cancel a workflow that has not ended.

        Needs a Kruxia Flow server at 0.13.0 or later. See
        `KruxiaFlow.cancel_workflow`.

        Args:
            workflow_id: Unique workflow execution ID

        Raises:
            WorkflowNotFoundError: If workflow not found
            WorkflowAlreadyEndedError: If the workflow has already completed
                or failed
            KruxiaFlowError: If cancellation fails
        """
        try:
            response = await self._client.post(
                f"/api/v1/workflows/{workflow_id}/cancel"
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 401:
                raise AuthenticationError("Authentication failed") from e
            if e.response.status_code == 404:
                raise WorkflowNotFoundError(
                    f"Workflow '{workflow_id}' not found"
                ) from e
            if e.response.status_code == 409:
                raise WorkflowAlreadyEndedError(
                    _conflict_message(e.response, workflow_id)
                ) from e
            raise KruxiaFlowError(
                f"Failed to cancel workflow: {e.response.status_code} - {e.response.text}"
            ) from e
        except httpx.RequestError as e:
            raise KruxiaFlowError(f"Request failed: {e}") from e

    async def close(self) -> None:
        """Close the client connection."""
        await self._client.aclose()

    async def __aenter__(self) -> "AsyncKruxiaFlow":
        """Async context manager entry."""
        return self

    async def __aexit__(self, *args: object) -> None:
        """Async context manager exit."""
        await self.close()
