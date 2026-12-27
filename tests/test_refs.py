"""References and arguments that once did nothing on the server (#20)."""

import warnings

import pytest
import yaml
from pydantic import ValidationError

from kruxiaflow import (
    Activity,
    ActivitySettings,
    BudgetSettings,
    CacheSettings,
    Dependency,
    EnvRef,
    Input,
    RetrySettings,
    ScriptActivity,
    SuccessSettings,
    Workflow,
    WorkflowSettings,
    in_,
    workflow,
)
from kruxiaflow.expressions import WORKFLOW_FIELDS, Literal, _WorkflowMeta
from kruxiaflow.models import ActivityOutputDefinition


class TestInputDefault:
    """A default is written into the reference, where the server applies it."""

    def test_no_default_is_the_plain_reference(self):
        assert str(Input("count")) == "{{INPUT.count}}"
        assert str(Input("count", type=int, required=False)) == "{{INPUT.count}}"

    @pytest.mark.parametrize(
        ("default", "written"),
        [
            (10, "10"),
            (0, "0"),
            (0.5, "0.5"),
            ("anon", "'anon'"),
            ("", "''"),
            ("it's", r"'it\'s'"),
            ("a\\b", r"'a\\b'"),
            (True, "true"),
            (False, "false"),
            ([], "[]"),
            (["x", 1, None, True], "['x', 1, none, true]"),
            (("x", "y"), "['x', 'y']"),
            ({}, "{}"),
            ({"k": 1, "deep": {"a": [1, 2]}}, "{'k': 1, 'deep': {'a': [1, 2]}}"),
        ],
    )
    def test_a_default_is_written_as_the_servers_default_filter(self, default, written):
        reference = Input("x", default=default)
        assert str(reference) == f"{{{{(INPUT.x | default({written}))}}}}"

    def test_in_a_parameter_and_in_text(self):
        count = Input("count", type=int, default=10)
        activity = Activity(
            key="a",
            activity_name="echo",
            parameters={"count": count, "text": f"{count} items"},
        )
        assert activity.to_dict()["parameters"] == {
            "count": "{{(INPUT.count | default(10))}}",
            "text": "{{(INPUT.count | default(10))}} items",
        }
        # And it survives the YAML the server receives
        written = yaml.safe_load(Workflow(name="w", activities=[activity]).to_yaml())
        assert written["activities"][0]["parameters"]["count"] == (
            "{{(INPUT.count | default(10))}}"
        )

    def test_required_and_type_are_kept_for_the_code_that_reads_them(self):
        reference = Input("count", type=int, required=False, default=10)
        assert reference.required is False
        assert reference.default == 10
        assert reference.to_schema() == {
            "required": False,
            "type": "integer",
            "default": 10,
        }


class TestLiterals:
    """Values inside a list or a dict are written in the server's words too."""

    def test_a_list_with_none_and_booleans(self):
        assert Literal([None, True, False, "a", 2])._to_template() == (
            "[none, true, false, 'a', 2]"
        )

    def test_in_with_such_a_list(self):
        step = Activity(key="a", activity_name="echo")
        assert str(in_(step["echo.x"], [None, "y"])) == "{{a.echo.x in [none, 'y']}}"

    def test_a_backslash_in_a_string_is_escaped(self):
        assert Literal("C:\\dir")._to_template() == r"'C:\\dir'"


class TestEnvRefIsDeprecated:
    def test_constructing_one_warns_and_says_what_to_use(self):
        with pytest.warns(DeprecationWarning) as caught:
            EnvRef("DATABASE_URL")

        message = str(caught[0].message)
        assert "'${DATABASE_URL}'" in message
        assert "does not replace it" in message
        for alternative in ("SecretRef", "Input", "os.environ['DATABASE_URL']"):
            assert alternative in message

    def test_the_warning_points_at_the_callers_line(self):
        with pytest.warns(DeprecationWarning) as caught:
            EnvRef("X")
        assert caught[0].filename == __file__

    def test_it_still_writes_what_it_wrote(self):
        with pytest.warns(DeprecationWarning):
            reference = EnvRef("DATABASE_URL")
        assert str(reference) == "${DATABASE_URL}"

    def test_nothing_else_warns(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            Input("x", default=1)
            _ = workflow.id
            Activity(key="a", activity_name="echo", parameters={"x": Input("x")})


class TestWorkflowMetadata:
    def test_the_fields_the_server_provides(self):
        assert WORKFLOW_FIELDS == ("id", "status")
        assert str(workflow.id) == "{{WORKFLOW.id}}"
        assert str(workflow.status) == "{{WORKFLOW.status}}"
        assert dir(workflow) == ["id", "status"]

    @pytest.mark.parametrize("name", ["name", "version", "definition_name", "ID"])
    def test_any_other_name_is_an_attribute_error(self, name):
        with pytest.raises(
            AttributeError,
            match=f"`workflow.{name}` is not workflow metadata the server provides. "
            "It provides: id, status",
        ):
            getattr(workflow, name)

    def test_hasattr_and_copying_behave(self):
        import copy

        assert hasattr(workflow, "id")
        assert not hasattr(workflow, "name")
        assert isinstance(copy.deepcopy(workflow), _WorkflowMeta)


class TestUnknownArgumentsAreRefused:
    """A misspelled argument is an error, as an unknown key is on the server."""

    @pytest.mark.parametrize(
        ("build", "misspelled"),
        [
            (
                lambda: Activity(key="a", activity_name="echo", paramters={}),
                "paramters",
            ),
            (
                lambda: Activity(key="a", activity_name="echo", depend_on=["b"]),
                "depend_on",
            ),
            (lambda: ActivitySettings(timeout=30), "timeout"),
            (lambda: ActivitySettings(retries=3), "retries"),
            (lambda: RetrySettings(attempts=3), "attempts"),
            (lambda: CacheSettings(ttl_seconds=60), "ttl_seconds"),
            (lambda: BudgetSettings(limit=1, on_exceed="abort"), "on_exceed"),
            (lambda: SuccessSettings(all_of=["a"], none_of=["b"]), "none_of"),
            (lambda: WorkflowSettings(timeout_seconds=30), "timeout_seconds"),
            (lambda: Dependency(activity_key="a", condition="x"), "condition"),
            (lambda: Workflow(name="w", activites=[]), "activites"),
            (lambda: Workflow(name="w", version="1.0.0"), "version"),
            (lambda: ActivityOutputDefinition(name="r", kind="file"), "kind"),
        ],
    )
    def test_each_model(self, build, misspelled):
        with pytest.raises(ValidationError) as raised:
            build()

        errors = raised.value.errors()
        assert [(e["type"], e["loc"]) for e in errors] == [
            ("extra_forbidden", (misspelled,))
        ]

    def test_in_a_dict_given_for_settings(self):
        with pytest.raises(ValidationError) as raised:
            Activity(
                key="a",
                activity_name="echo",
                settings={"retry": {"max_attempts": 3, "backoff": "exponential"}},
            )
        assert raised.value.errors()[0]["loc"] == ("settings", "retry", "backoff")

    def test_in_a_dict_given_for_workflow_settings(self):
        with pytest.raises(ValidationError) as raised:
            Workflow(name="w", settings={"success": {"all_off": ["a"]}})
        assert ("settings", "success", "all_off") in [
            e["loc"] for e in raised.value.errors()
        ]

    def test_an_attribute_that_does_not_exist_cannot_be_set(self):
        activity = Activity(key="a", activity_name="echo")
        with pytest.raises(ValueError, match="paramters"):
            activity.paramters = {"x": 1}

    def test_what_is_known_is_still_accepted(self):
        activity = Activity(
            key="a",
            worker="std",
            activity_name="echo",
            parameters={"x": 1},
            settings={"timeout_seconds": 30, "budget": {"limit": 1.0}},
            depends_on=[],
            outputs=["echo", {"name": "report", "type": "file"}],
            streaming=False,
            iteration_scoped=False,
        )
        written = Workflow(name="w", activities=[activity]).to_dict()
        # An output's type under the server's key, `type`, is read as its type
        assert written["activities"][0]["outputs"] == [
            "echo",
            {"name": "report", "type": "file"},
        ]

    def test_an_outputs_type_by_either_name(self):
        by_argument = ActivityOutputDefinition(name="r", output_type="file")
        by_key = ActivityOutputDefinition(name="r", type="file")
        assert by_argument == by_key
        assert by_key.output_type.value == "file"

    def test_a_script_activity_takes_the_arguments_of_an_activity(self):
        @ScriptActivity.from_function(
            inputs={"x": 1},
            depends_on=["earlier"],
            settings=ActivitySettings(timeout_seconds=30),
        )
        async def double(x):
            return {"y": x * 2}

        assert double.depends_on == ["earlier"]
        assert double.settings.timeout_seconds == 30
