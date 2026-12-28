"""API client for Kruxia Flow server."""

import os
from collections.abc import AsyncGenerator, Generator
from typing import Any

import httpx

from .models import Workflow

_TOKEN_PATH = "/api/v1/oauth/token"

_NO_CREDENTIALS_MESSAGE = (
    "Authentication failed: no credentials were set. Pass client_id and "
    "client_secret (or set KRUXIAFLOW_CLIENT_ID and KRUXIAFLOW_CLIENT_SECRET), "
    "or pass api_token (or set KRUXIAFLOW_TOKEN)."
)


def _resolve_token(api_token: str | None) -> str | None:
    """Return the bearer token to send, or None if no token was given.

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


def _resolve_client_credentials(
    client_id: str | None, client_secret: str | None
) -> tuple[str, str] | None:
    """Return the client id and secret to sign in with, or None if neither is set.

    Each comes from its argument or, failing that, from the variable the worker
    reads. One without the other raises ``ValueError``: it cannot sign in, and
    sending requests with no credential would hide the mistake.
    """
    client_id = client_id or os.environ.get("KRUXIAFLOW_CLIENT_ID", "")
    client_secret = client_secret or os.environ.get("KRUXIAFLOW_CLIENT_SECRET", "")
    if client_id and not client_secret:
        raise ValueError(
            "client_id is set but client_secret is not. Pass client_secret or "
            "set the KRUXIAFLOW_CLIENT_SECRET environment variable."
        )
    if client_secret and not client_id:
        raise ValueError(
            "client_secret is set but client_id is not. Pass client_id or "
            "set the KRUXIAFLOW_CLIENT_ID environment variable."
        )
    return (client_id, client_secret) if client_id else None


def _raise_no_credentials(response: httpx.Response) -> None:
    """Response hook for a client with no credentials: explain a 401."""
    if response.status_code == 401:
        raise AuthenticationError(_NO_CREDENTIALS_MESSAGE)


async def _araise_no_credentials(response: httpx.Response) -> None:
    """Async response hook for a client with no credentials: explain a 401."""
    _raise_no_credentials(response)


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


class _ClientCredentials(httpx.Auth):
    """Signs in with a client id and secret, and again when a token is refused.

    The token is requested on the first request and kept. When the server
    answers 401, a new token is requested and the request is sent once more.
    A token given at the start is the one tried first.

    The sign-in is sent on a connection of its own, never on one the client
    has used. A server may close the connection it answered 401 on without
    saying so (the Kruxia Flow server does, when it refuses a request before
    the request's body has arrived), and a sign-in sent on that connection
    gets no answer. By the time the sign-in has been answered, the client's
    own connections show that the server closed them, and the request that
    was refused is sent again on one that is open.

    The sync and the async flow are the same but for how they wait. Requests
    made at the same time before the first token arrives may each sign in;
    every token they get is a good one.
    """

    def __init__(
        self,
        api_url: str,
        client_id: str,
        client_secret: str,
        token: str | None = None,
    ):
        self._token_url = f"{api_url}{_TOKEN_PATH}"
        self._client_id = client_id
        self._client_secret = client_secret
        self._token = token

    def sync_auth_flow(
        self, request: httpx.Request
    ) -> Generator[httpx.Request, httpx.Response, None]:
        token = self._token
        if token is None:
            token = self._sign_in(request)
        request.headers["Authorization"] = f"Bearer {token}"
        response = yield request

        if response.status_code == 401:
            # Unless another request has renewed the token in the meantime
            if self._token == token:
                self._sign_in(request)
            request.headers["Authorization"] = f"Bearer {self._token}"
            yield request

    async def async_auth_flow(
        self, request: httpx.Request
    ) -> AsyncGenerator[httpx.Request, httpx.Response]:
        token = self._token
        if token is None:
            token = await self._asign_in(request)
        request.headers["Authorization"] = f"Bearer {token}"
        response = yield request

        if response.status_code == 401:
            # Unless another request has renewed the token in the meantime
            if self._token == token:
                await self._asign_in(request)
            request.headers["Authorization"] = f"Bearer {self._token}"
            yield request

    def _sign_in(self, request: httpx.Request) -> str:
        """Request a token with the client id and secret, and keep it."""
        with httpx.Client() as client:
            response = client.post(self._token_url, **self._sign_in_args(request))
        return self._keep_token(response)

    async def _asign_in(self, request: httpx.Request) -> str:
        """Request a token with the client id and secret, and keep it."""
        async with httpx.AsyncClient() as client:
            response = await client.post(self._token_url, **self._sign_in_args(request))
        return self._keep_token(response)

    def _sign_in_args(self, request: httpx.Request) -> dict[str, Any]:
        """The body of a sign-in, and the timeout of the request it is for."""
        timeout = request.extensions.get("timeout")
        return {
            "json": {
                "grant_type": "client_credentials",
                "client_id": self._client_id,
                "client_secret": self._client_secret,
            },
            "extensions": {"timeout": timeout} if timeout else None,
        }

    def _keep_token(self, response: httpx.Response) -> str:
        """The token in the server's answer to a sign-in, kept for later."""
        if response.status_code in (400, 401):
            reason = _server_message(response)
            raise AuthenticationError(
                "Authentication failed: the server refused the client "
                f"credentials (client id '{self._client_id}')"
                + (f": {reason}" if reason else "")
            )
        if response.status_code != 200:
            raise KruxiaFlowError(
                f"Token request failed: {response.status_code} - {response.text}"
            )
        try:
            token = response.json()["access_token"]
        except (ValueError, KeyError, TypeError) as error:
            raise KruxiaFlowError(
                "Token request failed: the server's answer has no access_token"
            ) from error
        self._token = token
        return token


def _authentication(
    api_url: str,
    api_token: str | None,
    client_id: str | None,
    client_secret: str | None,
) -> tuple[dict[str, str] | None, httpx.Auth | None]:
    """The headers and the auth a client sends its requests with.

    - A client id and secret: the client signs in, starting from the token if
      one is given too
    - A token alone: it is sent as it is
    - Neither: no `Authorization` header is sent
    """
    token = _resolve_token(api_token)
    credentials = _resolve_client_credentials(client_id, client_secret)
    if credentials:
        return None, _ClientCredentials(api_url, *credentials, token=token)
    if token:
        return {"Authorization": f"Bearer {token}"}, None
    return None, None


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
            client_id="kruxiaflow-local",
            client_secret=os.environ["KRUXIAFLOW_CLIENT_SECRET"],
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
        client_id: str | None = None,
        client_secret: str | None = None,
        timeout: float = 30.0,
    ):
        """Create a new Kruxia Flow client.

        Args:
            api_url: Base URL for the API server (default: KRUXIAFLOW_API_URL env var)
            api_token: A token or an API key, sent as it is (default:
                KRUXIAFLOW_TOKEN env var). A ``"${VAR}"`` value is read from
                that environment variable. The client cannot renew a token:
                when it expires, requests raise ``AuthenticationError``.
            client_id: OAuth client id (default: KRUXIAFLOW_CLIENT_ID env var).
                With a client id and secret the client signs in on its first
                request, and signs in again when the server refuses its token.
            client_secret: OAuth client secret (default:
                KRUXIAFLOW_CLIENT_SECRET env var)
            timeout: Request timeout in seconds (default: 30.0)

        Given both a token and a client id and secret, the client sends the
        token first and signs in when the server refuses it. Given neither, it
        sends no Authorization header.

        Raises:
            ValueError: If api_url is not provided and not in environment,
                only one of client_id and client_secret is set, or api_token
                is a ``"${VAR}"`` reference to an unset variable
        """
        self._api_url = (api_url or os.environ.get("KRUXIAFLOW_API_URL", "")).rstrip(
            "/"
        )
        if not self._api_url:
            raise ValueError(
                "api_url is required. Pass it directly or set KRUXIAFLOW_API_URL environment variable."
            )
        headers, auth = _authentication(
            self._api_url, api_token, client_id, client_secret
        )

        # No credentials: send no Authorization header, and explain a 401 if
        # one comes.
        self._client = httpx.Client(
            base_url=self._api_url,
            headers=headers,
            auth=auth,
            event_hooks=(
                None if headers or auth else {"response": [_raise_no_credentials]}
            ),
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
            client_id="kruxiaflow-local",
            client_secret=os.environ["KRUXIAFLOW_CLIENT_SECRET"],
        ) as client:
            result = await client.deploy(workflow)
    """

    def __init__(
        self,
        api_url: str | None = None,
        api_token: str | None = None,
        *,
        client_id: str | None = None,
        client_secret: str | None = None,
        timeout: float = 30.0,
    ):
        """Create a new async Kruxia Flow client.

        Args:
            api_url: Base URL for the API server (default: KRUXIAFLOW_API_URL env var)
            api_token: A token or an API key, sent as it is (default:
                KRUXIAFLOW_TOKEN env var). A ``"${VAR}"`` value is read from
                that environment variable. The client cannot renew a token:
                when it expires, requests raise ``AuthenticationError``.
            client_id: OAuth client id (default: KRUXIAFLOW_CLIENT_ID env var).
                With a client id and secret the client signs in on its first
                request, and signs in again when the server refuses its token.
            client_secret: OAuth client secret (default:
                KRUXIAFLOW_CLIENT_SECRET env var)
            timeout: Request timeout in seconds (default: 30.0)

        Given both a token and a client id and secret, the client sends the
        token first and signs in when the server refuses it. Given neither, it
        sends no Authorization header.

        Raises:
            ValueError: If api_url is not provided and not in environment,
                only one of client_id and client_secret is set, or api_token
                is a ``"${VAR}"`` reference to an unset variable
        """
        self._api_url = (api_url or os.environ.get("KRUXIAFLOW_API_URL", "")).rstrip(
            "/"
        )
        if not self._api_url:
            raise ValueError(
                "api_url is required. Pass it directly or set KRUXIAFLOW_API_URL environment variable."
            )
        headers, auth = _authentication(
            self._api_url, api_token, client_id, client_secret
        )

        # No credentials: send no Authorization header, and explain a 401 if
        # one comes.
        self._client = httpx.AsyncClient(
            base_url=self._api_url,
            headers=headers,
            auth=auth,
            event_hooks=(
                None if headers or auth else {"response": [_araise_no_credentials]}
            ),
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
