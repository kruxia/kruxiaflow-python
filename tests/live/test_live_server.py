"""The SDK against a real Kruxia Flow server.

The other tests mock the server, so they pass on anything the SDK and its
mocks agree on, right or wrong. Every bug these tests cover reached a release
that way: routes the server never had (#16), settings written where it does
not read them (#6), a status and a condition syntax it does not have (#11,
#18), a fallback it refuses (#10). Here the server is the judge.
"""

import asyncio
import importlib.util
from pathlib import Path
from typing import ClassVar

import httpx
import pytest
import yaml

from kruxiaflow import (
    Activity,
    ActivitySettings,
    AsyncKruxiaFlow,
    CacheSettings,
    Dependency,
    DeploymentError,
    DuplicateWorkflowError,
    Input,
    RetrySettings,
    SuccessSettings,
    Workflow,
    WorkflowAlreadyEndedError,
    WorkflowNotFoundError,
    WorkflowSettings,
    and_,
    contains,
    in_,
    is_not_null,
    is_null,
    not_,
    or_,
    workflow,
)

EXAMPLES = Path(__file__).parent.parent.parent / "examples"


def echo(key: str, **kwargs) -> Activity:
    kwargs.setdefault("parameters", {"message": key})
    return Activity(key=key, worker="std", activity_name="echo", **kwargs)


def statuses(ended_workflow: dict) -> dict[str, str]:
    return {a["activity_key"]: a["status"] for a in ended_workflow["activities"]}


class TestClient:
    def test_deploy_start_and_read(self, client, unique, ended):
        name = unique("greet")
        hello = echo(
            "hello",
            parameters={
                "message": f"Hello, {Input('name')}",
                "count": Input("count"),
                "workflow_id": workflow.id,
            },
            outputs=["echo"],
        )

        deployed = client.deploy(Workflow(name=name, activities=[hello]))
        assert deployed["name"] == name
        assert deployed["version"]
        assert "unchanged" not in deployed

        started = client.start_workflow(name, inputs={"name": "Ada", "count": 3})
        assert started["definition_name"] == name
        assert started["definition_version"] == deployed["version"]

        done = ended(started["workflow_id"])
        assert done["status"] == "completed"
        assert statuses(done) == {"hello": "completed"}

        value = {
            "message": "Hello, Ada",
            "count": 3,
            "workflow_id": started["workflow_id"],
        }
        output = client.get_activity_output(started["workflow_id"], "hello")
        assert output["output"][0]["value"] == value
        outputs = client.get_workflow_output(started["workflow_id"])
        assert outputs["outputs"]["hello"]["output"][0]["value"] == value

    def test_the_same_definition_again_makes_no_new_version(self, client, unique):
        definition = Workflow(name=unique("same"), activities=[echo("a")])

        first = client.deploy(definition)
        second = client.deploy(definition)

        assert second["version"] == first["version"]
        assert second["unchanged"] is True

    def test_a_changed_definition_is_a_new_version_and_both_can_be_started(
        self, client, unique, ended
    ):
        name = unique("versions")
        first = client.deploy(Workflow(name=name, activities=[echo("a")]))
        second = client.deploy(Workflow(name=name, activities=[echo("a"), echo("b")]))
        assert second["version"] != first["version"]

        latest = client.start_workflow(name)
        earlier = client.start_workflow(name, version=first["version"])

        assert statuses(ended(latest["workflow_id"])) == {
            "a": "completed",
            "b": "completed",
        }
        assert statuses(ended(earlier["workflow_id"])) == {"a": "completed"}

    def test_a_definition_the_server_refuses_says_why(self, client, unique):
        best = echo("best")
        fallback = echo("fallback", depends_on=[Dependency.on(best, best.failed)])
        refused = Workflow(name=unique("refused"), activities=[best, fallback])

        with pytest.raises(DeploymentError) as raised:
            client.deploy(refused)

        # The server's reason, in words and not as the JSON it came in
        assert "settings.success" in str(raised.value)
        assert '{"error"' not in str(raised.value)

    def test_a_definition_that_is_not_deployed(self, client, unique):
        with pytest.raises(WorkflowNotFoundError, match="not found"):
            client.start_workflow(unique("never_deployed"))

    def test_a_unique_key_starts_once(self, client, unique):
        name = unique("once")
        client.deploy(Workflow(name=name, activities=[echo("a")]))

        client.start_workflow(name, unique_key=name)
        with pytest.raises(DuplicateWorkflowError, match=name):
            client.start_workflow(name, unique_key=name)

    def test_a_workflow_that_does_not_exist(self, client):
        with pytest.raises(WorkflowNotFoundError):
            client.get_workflow("019b0000-0000-7000-8000-000000000000")

    def test_cancel(self, client, unique, ended):
        name = unique("cancel")
        # The second step waits a minute, so the workflow is still running
        waiting = echo(
            "waiting", settings=ActivitySettings(delay="60s"), depends_on=["first"]
        )
        client.deploy(Workflow(name=name, activities=[echo("first"), waiting]))
        started = client.start_workflow(name)

        client.cancel_workflow(started["workflow_id"])

        assert ended(started["workflow_id"])["status"] == "cancelled"
        # Cancelling again is not an error
        client.cancel_workflow(started["workflow_id"])

    def test_cancel_a_workflow_that_has_ended(self, client, unique, ended):
        name = unique("ended")
        client.deploy(Workflow(name=name, activities=[echo("a")]))
        started = client.start_workflow(name)
        ended(started["workflow_id"])

        with pytest.raises(WorkflowAlreadyEndedError, match="already completed"):
            client.cancel_workflow(started["workflow_id"])

    def test_the_async_client(self, live_url, token, unique):
        name = unique("async")
        definition = Workflow(name=name, activities=[echo("a", outputs=["echo"])])

        async def run() -> dict:
            async with AsyncKruxiaFlow(api_url=live_url, api_token=token) as client:
                deployed = await client.deploy(definition)
                started = await client.start_workflow(name, inputs={"x": 1})
                assert started["definition_version"] == deployed["version"]
                for _ in range(300):
                    status = await client.get_workflow(started["workflow_id"])
                    if status["status"] == "completed":
                        break
                    await asyncio.sleep(0.1)
                assert status["status"] == "completed"
                outputs = await client.get_workflow_output(started["workflow_id"])
                output = await client.get_activity_output(started["workflow_id"], "a")
                with pytest.raises(WorkflowAlreadyEndedError):
                    await client.cancel_workflow(started["workflow_id"])
                with pytest.raises(WorkflowNotFoundError):
                    await client.start_workflow(name + "_never_deployed")
                return {"outputs": outputs, "output": output}

        result = asyncio.run(run())
        assert result["output"]["output"][0]["value"] == {"message": "a"}
        assert result["outputs"]["outputs"]["a"]["status"] == "completed"


class TestDefinitions:
    """What the SDK writes is a definition the server reads, and reads as meant."""

    def run(self, client, ended, definition: Workflow, **inputs) -> dict:
        client.deploy(definition)
        started = client.start_workflow(definition.name, inputs=inputs)
        return ended(started["workflow_id"])

    def test_every_setting_is_accepted(self, client, unique, ended):
        everything = echo(
            "everything",
            iteration_scoped=False,
            streaming=False,
            settings=ActivitySettings(
                timeout_seconds=30,
                retry=RetrySettings(
                    max_attempts=2, base_seconds=1, factor=2.0, max_seconds=5
                ),
                cache=CacheSettings(ttl=60),
            ),
        )
        definition = Workflow(
            name=unique("settings"),
            activities=[everything],
            settings=WorkflowSettings(
                timeout=600,
                max_retries=1,
                success=SuccessSettings(all_of=[everything]),
            ),
        )

        done = self.run(client, ended, definition)

        assert done["status"] == "completed"

    def test_a_fallback_runs_when_the_first_choice_fails(self, client, unique, ended):
        # Nothing listens on port 1, and one attempt is all it gets
        best = Activity(
            key="best",
            worker="std",
            activity_name="http_request",
            parameters={"method": "GET", "url": "http://127.0.0.1:1/"},
            settings=ActivitySettings(
                retry=RetrySettings(max_attempts=1), timeout_seconds=10
            ),
        )
        fallback = echo("fallback", depends_on=[Dependency.on(best, best.failed)])
        definition = Workflow(
            name=unique("fallback"),
            activities=[best, fallback],
            settings=WorkflowSettings(success=SuccessSettings(any_of=[best, fallback])),
        )

        done = self.run(client, ended, definition)

        assert done["status"] == "completed"
        assert statuses(done) == {"best": "failed", "fallback": "completed"}

    def test_a_fallback_is_skipped_when_the_first_choice_completes(
        self, client, unique, ended
    ):
        best = echo("best")
        fallback = echo("fallback", depends_on=[Dependency.on(best, best.failed)])
        after = echo("after", depends_on=[Dependency.on(best, best.succeeded)])
        definition = Workflow(
            name=unique("no_fallback"),
            activities=[best, fallback, after],
            settings=WorkflowSettings(success=SuccessSettings(any_of=[best, fallback])),
        )

        done = self.run(client, ended, definition)

        assert done["status"] == "completed"
        assert statuses(done) == {
            "best": "completed",
            "fallback": "skipped",
            "after": "completed",
        }

    def test_conditions(self, client, unique, ended):
        """Each condition is one step: it runs if the condition holds."""
        source = echo(
            "source",
            parameters={
                "n": 5,
                "label": "urgent",
                "text": "an error here",
                "tags": ["x", "y"],
                "nothing": None,
                "quote": "it's",
            },
            outputs=["echo"],
        )

        def out(path: str):
            return source[f"echo.{path}"]

        conditions = {
            # name: (condition, whether its step runs)
            "gt": (out("n") > 1, True),
            "le": (out("n") <= 1, False),
            "eq": (out("label") == "urgent", True),
            "ne": (out("label") != "urgent", False),
            "quote": (out("quote") == "it's", True),
            "and_op": ((out("n") > 1) & (out("label") == "urgent"), True),
            "and_op_no": ((out("n") > 1) & (out("label") == "low"), False),
            "or_op": ((out("n") > 100) | (out("label") == "urgent"), True),
            "or_op_no": ((out("n") > 100) | (out("label") == "low"), False),
            "not_op": (~(out("n") > 100), True),
            "not_op_no": (~(out("n") > 1), False),
            "and_fn": (
                and_(out("n") > 1, out("n") < 10, out("label") == "urgent"),
                True,
            ),
            "or_fn": (or_(out("n") > 100, out("n") < 10), True),
            "not_fn": (not_(out("n") > 1), False),
            "null_is_null": (is_null(out("nothing")), True),
            "missing_is_null": (is_null(out("missing")), True),
            "value_is_null": (is_null(out("n")), False),
            "value_not_null": (is_not_null(out("n")), True),
            "null_not_null": (is_not_null(out("nothing")), False),
            "null_eq_none": (out("nothing") == None, True),  # noqa: E711
            "value_eq_none": (out("n") == None, False),  # noqa: E711
            "value_ne_none": (out("n") != None, True),  # noqa: E711
            "contains_text": (contains(out("text"), "error"), True),
            "contains_text_no": (contains(out("text"), "zzz"), False),
            "contains_item": (contains(out("tags"), "x"), True),
            "in_list": (in_(out("label"), ["urgent", "high"]), True),
            "in_list_no": (in_(out("label"), ["low"]), False),
            "succeeded": (source.succeeded, True),
        }
        steps = [
            echo(name, depends_on=[Dependency.on(source, condition)])
            for name, (condition, _) in conditions.items()
        ]
        definition = Workflow(name=unique("conditions"), activities=[source, *steps])

        done = self.run(client, ended, definition)

        assert done["status"] == "completed", done
        expected = {
            name: "completed" if runs else "skipped"
            for name, (_, runs) in conditions.items()
        }
        assert statuses(done) == {"source": "completed", **expected}

    def test_references_keep_their_type(self, client, unique, ended):
        source = echo(
            "source", parameters={"n": 5, "items": [1, {"k": "v"}]}, outputs=["echo"]
        )
        reader = echo(
            "reader",
            parameters={
                "number": source["echo.n"],
                "first": source["echo.items[0]"],
                "object": source["echo.items[1]"],
                "text": f"n is {source['echo.n']}",
                "status": workflow.status,
            },
            outputs=["echo"],
            depends_on=["source"],
        )
        definition = Workflow(name=unique("references"), activities=[source, reader])
        client.deploy(definition)
        started = client.start_workflow(definition.name)
        ended(started["workflow_id"])

        output = client.get_activity_output(started["workflow_id"], "reader")

        assert output["output"][0]["value"] == {
            "number": 5,
            "first": 1,
            "object": {"k": "v"},
            "text": "n is 5",
            "status": "running",
        }


class TestInputDefaults:
    """A default is applied by the server when the input is not given (#20)."""

    DEFAULTS: ClassVar[dict] = {
        "count": 10,
        "ratio": 0.5,
        "name": "it's \\ anon",
        "flag": False,
        "tags": ["x", None, True],
        "options": {"k": 1, "deep": {"a": [1, 2]}},
    }

    def run(self, client, ended, unique, **inputs) -> tuple[dict, dict]:
        references = {
            name: Input(name, default=default)
            for name, default in self.DEFAULTS.items()
        }
        count = references["count"]
        source = echo(
            "source",
            parameters={
                **references,
                "plain": Input("plain"),
                "text": f"{count} items",
            },
            outputs=["echo"],
        )
        # A default inside a condition, on either side of an operator
        at_default = echo(
            "at_default",
            depends_on=[Dependency.on(source, in_(count, [10, 99]))],
        )
        reached = echo(
            "reached",
            depends_on=[Dependency.on(source, source["echo.count"] >= count)],
        )
        definition = Workflow(
            name=unique("defaults"), activities=[source, at_default, reached]
        )
        client.deploy(definition)
        started = client.start_workflow(definition.name, inputs=inputs)
        done = ended(started["workflow_id"])
        assert done["status"] == "completed", done
        output = client.get_activity_output(started["workflow_id"], "source")
        return output["output"][0]["value"], statuses(done)

    def test_nothing_given_takes_every_default_with_its_type(
        self, client, ended, unique
    ):
        value, ran = self.run(client, ended, unique)

        assert value == {**self.DEFAULTS, "plain": None, "text": "10 items"}
        assert ran == {
            "source": "completed",
            "at_default": "completed",
            "reached": "completed",
        }

    def test_what_is_given_is_used(self, client, ended, unique):
        given = {
            "count": 3,
            "ratio": 2.5,
            "name": "Ada",
            "flag": True,
            "tags": [],
            "options": {},
            "plain": 1,
        }

        value, ran = self.run(client, ended, unique, **given)

        assert value == {**given, "text": "3 items"}
        assert ran["at_default"] == "skipped"
        assert ran["reached"] == "completed"

    def test_an_input_given_as_null_stays_null(self, client, ended, unique):
        value, _ = self.run(client, ended, unique, count=None, name=None)

        assert value["count"] is None
        assert value["name"] is None
        assert value["ratio"] == 0.5


def example_workflows() -> list[tuple[str, Workflow | str]]:
    """Every example: the workflows the `.py` files build, and the `.yaml` files."""
    found: list[tuple[str, Workflow | str]] = []
    for path in sorted(EXAMPLES.glob("[0-9]*.py")):
        spec = importlib.util.spec_from_file_location(f"live_example_{path.stem}", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        found += [
            (path.name, value)
            for value in vars(module).values()
            if isinstance(value, Workflow)
        ]
    found += [(path.name, path.read_text()) for path in sorted(EXAMPLES.glob("*.yaml"))]
    return found


EXAMPLE_WORKFLOWS = example_workflows()


@pytest.mark.parametrize(
    ("name", "example"),
    EXAMPLE_WORKFLOWS,
    ids=[f"{name}:{n}" for n, (name, _) in enumerate(EXAMPLE_WORKFLOWS)],
)
def test_every_example_deploys(client, live_url, token, name, example):
    """Deployed under its own name: deploying is idempotent, and nothing is run."""
    if isinstance(example, Workflow):
        deployed = client.deploy(example)
        assert deployed["name"] == example.name
        return
    # A YAML example is deployed as it is written, as a user would with curl
    response = httpx.post(
        f"{live_url}/api/v1/workflow_definitions",
        content=example,
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code in (200, 201), f"{name}: {response.text}"
    assert response.json()["name"] == yaml.safe_load(example)["name"]
