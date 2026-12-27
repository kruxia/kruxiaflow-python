"""What the clients send is what the server reads (#16).

`deploy()` and `start_workflow()` once called routes the server never had, and
the tests mocked those same routes, so they passed. These tests pin the
requests to the server's API as it is at 0.16.1: the route, the body and the
answers. `tests/live/` runs the same calls against a real server.
"""

import asyncio
import json

import pytest
import yaml
from pytest_httpx import HTTPXMock

from kruxiaflow import (
    Activity,
    AsyncKruxiaFlow,
    AuthenticationError,
    DeploymentError,
    DuplicateWorkflowError,
    KruxiaFlow,
    KruxiaFlowError,
    Workflow,
    WorkflowNotFoundError,
)

from .server_shape import assert_server_shape

URL = "http://localhost:8080"
DEFINITIONS = f"{URL}/api/v1/workflow_definitions"
WORKFLOWS = f"{URL}/api/v1/workflows"

DEPLOYED = {
    "name": "greet",
    "version": "20261227.161701.675965",
    "created_at": "2026-12-27T16:17:01.675965Z",
}
STARTED = {
    "workflow_id": "01a2b84a-86f0-7c41-858c-44016b453f32",
    "definition_name": "greet",
    "definition_version": "20261227.161701.675965",
    "status": "created",
    "created_at": "2026-12-27T16:17:01.680812Z",
}


def error(code: str, message: str, **field_errors: list[str]) -> dict:
    """An error as the server answers it."""
    body: dict = {"error": {"code": code, "message": message}}
    if field_errors:
        body["error"]["details"] = {"field_errors": field_errors}
    return body


@pytest.fixture
def workflow() -> Workflow:
    hello = Activity(key="hello", activity_name="echo", parameters={"message": "hi"})
    return Workflow(name="greet", activities=[hello])


@pytest.fixture(params=["sync", "async"])
def call(request):
    """Call a client method by name, on the sync or the async client."""

    def sync_call(method: str, *args, **kwargs):
        with KruxiaFlow(api_url=URL, api_token="token") as client:
            return getattr(client, method)(*args, **kwargs)

    def async_call(method: str, *args, **kwargs):
        async def run():
            async with AsyncKruxiaFlow(api_url=URL, api_token="token") as client:
                return await getattr(client, method)(*args, **kwargs)

        return asyncio.run(run())

    return sync_call if request.param == "sync" else async_call


class TestDeploy:
    def test_the_definition_goes_to_the_definitions_route_as_yaml(
        self, httpx_mock: HTTPXMock, call, workflow
    ):
        httpx_mock.add_response(
            method="POST", url=DEFINITIONS, status_code=201, json=DEPLOYED
        )

        assert call("deploy", workflow) == DEPLOYED

        request = httpx_mock.get_request()
        assert request.url.path == "/api/v1/workflow_definitions"
        assert request.headers["content-type"] == "application/yaml"
        assert request.headers["authorization"] == "Bearer token"
        # The body is the YAML the workflow prints, and a definition the server reads
        assert request.content.decode() == workflow.to_yaml()
        sent = yaml.safe_load(request.content)
        assert sent == workflow.to_dict()
        assert_server_shape(sent)

    def test_an_unchanged_definition_is_answered_200(
        self, httpx_mock: HTTPXMock, call, workflow
    ):
        unchanged = {**DEPLOYED, "unchanged": True}
        httpx_mock.add_response(
            method="POST", url=DEFINITIONS, status_code=200, json=unchanged
        )

        assert call("deploy", workflow) == unchanged

    def test_a_refused_definition_says_why(self, httpx_mock: HTTPXMock, call, workflow):
        httpx_mock.add_response(
            method="POST",
            url=DEFINITIONS,
            status_code=422,
            json=error(
                "VALIDATION_ERROR",
                "Validation failed",
                **{
                    "activities[1].depends_on": ["that dependency can never apply"],
                    "settings.success": ["`x` is not an activity", "second problem"],
                },
            ),
        )

        with pytest.raises(DeploymentError) as raised:
            call("deploy", workflow)

        assert str(raised.value) == (
            "Deployment failed: 422 - Validation failed: "
            "activities[1].depends_on: that dependency can never apply; "
            "settings.success: `x` is not an activity; "
            "settings.success: second problem"
        )

    def test_an_error_that_is_not_json_is_given_as_it_came(
        self, httpx_mock: HTTPXMock, call, workflow
    ):
        httpx_mock.add_response(
            method="POST", url=DEFINITIONS, status_code=500, text="upstream is down"
        )

        with pytest.raises(DeploymentError, match="500 - upstream is down"):
            call("deploy", workflow)

    @pytest.mark.parametrize(
        "body",
        [
            {"error": "refused"},
            {"error": {"code": "X"}},
            {"error": {"message": ""}},
            {"error": {"message": "Refused", "details": "none"}},
            {"error": {"message": "Refused", "details": {"field_errors": []}}},
            ["refused"],
        ],
    )
    def test_an_error_of_another_shape_is_still_reported(
        self, httpx_mock: HTTPXMock, call, workflow, body
    ):
        httpx_mock.add_response(
            method="POST", url=DEFINITIONS, status_code=422, json=body
        )

        with pytest.raises(DeploymentError, match="Deployment failed: 422 - "):
            call("deploy", workflow)

    def test_a_field_error_that_is_not_a_list(
        self, httpx_mock: HTTPXMock, call, workflow
    ):
        body = {"error": {"details": {"field_errors": {"definition": "bad YAML"}}}}
        httpx_mock.add_response(
            method="POST", url=DEFINITIONS, status_code=422, json=body
        )

        with pytest.raises(
            DeploymentError, match="Validation failed: definition: bad YAML"
        ):
            call("deploy", workflow)

    def test_a_token_that_is_not_accepted(self, httpx_mock: HTTPXMock, call, workflow):
        httpx_mock.add_response(method="POST", url=DEFINITIONS, status_code=401)

        with pytest.raises(AuthenticationError):
            call("deploy", workflow)


class TestStartWorkflow:
    def test_the_start_goes_to_the_workflows_route(self, httpx_mock: HTTPXMock, call):
        httpx_mock.add_response(
            method="POST", url=WORKFLOWS, status_code=201, json=STARTED
        )

        assert call("start_workflow", "greet", inputs={"name": "Ada"}) == STARTED

        request = httpx_mock.get_request()
        assert request.url.path == "/api/v1/workflows"
        assert json.loads(request.content) == {
            "definition_name": "greet",
            "input": {"name": "Ada"},
        }

    def test_input_is_sent_when_there_are_no_inputs(self, httpx_mock: HTTPXMock, call):
        """The server requires `input`, and requires it to be an object."""
        httpx_mock.add_response(
            method="POST", url=WORKFLOWS, status_code=201, json=STARTED
        )

        call("start_workflow", "greet")

        assert json.loads(httpx_mock.get_request().content) == {
            "definition_name": "greet",
            "input": {},
        }

    def test_version_and_unique_key_are_sent_when_given(
        self, httpx_mock: HTTPXMock, call
    ):
        httpx_mock.add_response(
            method="POST", url=WORKFLOWS, status_code=201, json=STARTED
        )

        call(
            "start_workflow",
            "greet",
            inputs={"name": "Ada"},
            version="20261227.161701.675965",
            unique_key="order-17",
        )

        assert json.loads(httpx_mock.get_request().content) == {
            "definition_name": "greet",
            "input": {"name": "Ada"},
            "version": "20261227.161701.675965",
            "unique_key": "order-17",
        }

    def test_a_definition_that_is_not_deployed(self, httpx_mock: HTTPXMock, call):
        message = (
            "Not found: Workflow definition 'greet' not found. No versions deployed."
        )
        httpx_mock.add_response(
            method="POST",
            url=WORKFLOWS,
            status_code=404,
            json=error("NOT_FOUND", message),
        )

        with pytest.raises(WorkflowNotFoundError) as raised:
            call("start_workflow", "greet")

        assert str(raised.value) == message

    def test_a_404_with_no_reason(self, httpx_mock: HTTPXMock, call):
        httpx_mock.add_response(method="POST", url=WORKFLOWS, status_code=404)

        with pytest.raises(
            WorkflowNotFoundError, match="Workflow definition 'greet' not found"
        ):
            call("start_workflow", "greet")

    def test_a_second_start_with_the_same_unique_key(self, httpx_mock: HTTPXMock, call):
        message = "Conflict: Workflow with unique_key 'order-17' already exists"
        httpx_mock.add_response(
            method="POST",
            url=WORKFLOWS,
            status_code=409,
            json=error("CONFLICT", message),
        )

        with pytest.raises(DuplicateWorkflowError) as raised:
            call("start_workflow", "greet", unique_key="order-17")

        assert str(raised.value) == message
        assert isinstance(raised.value, KruxiaFlowError)

    def test_a_409_with_no_reason(self, httpx_mock: HTTPXMock, call):
        httpx_mock.add_response(method="POST", url=WORKFLOWS, status_code=409)

        with pytest.raises(DuplicateWorkflowError, match="already started with this"):
            call("start_workflow", "greet", unique_key="order-17")

    def test_inputs_the_server_refuses(self, httpx_mock: HTTPXMock, call):
        httpx_mock.add_response(
            method="POST",
            url=WORKFLOWS,
            status_code=422,
            json=error(
                "VALIDATION_ERROR",
                "Validation failed",
                input=["Input must be a JSON object"],
            ),
        )

        with pytest.raises(KruxiaFlowError) as raised:
            call("start_workflow", "greet", inputs=["not", "an", "object"])

        assert str(raised.value) == (
            "Failed to start workflow: 422 - Validation failed: "
            "input: Input must be a JSON object"
        )

    def test_a_token_that_is_not_accepted(self, httpx_mock: HTTPXMock, call):
        httpx_mock.add_response(method="POST", url=WORKFLOWS, status_code=401)

        with pytest.raises(AuthenticationError):
            call("start_workflow", "greet")
