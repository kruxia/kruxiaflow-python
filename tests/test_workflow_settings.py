"""Workflow-level settings: timeout, max_retries, budget and success (#10)."""

import pytest
import yaml

from kruxiaflow import (
    Activity,
    BudgetAction,
    BudgetSettings,
    Dependency,
    SuccessSettings,
    Workflow,
    WorkflowSettings,
)

from .server_shape import assert_server_shape


def step(key: str, **kwargs) -> Activity:
    return Activity(key=key, activity_name="echo", **kwargs)


def served(workflow: Workflow) -> dict:
    """The definition as the server receives it, checked against its shape."""
    definition = yaml.safe_load(workflow.to_yaml())
    assert_server_shape(definition)
    return definition


class TestNoSettings:
    def test_nothing_is_written_when_none_is_set(self):
        workflow = Workflow(name="w", activities=[step("a")])
        assert "settings" not in workflow.to_dict()
        assert "settings" not in served(workflow)

    def test_empty_settings_write_nothing(self):
        workflow = Workflow(
            name="w", activities=[step("a")], settings=WorkflowSettings()
        )
        assert list(workflow.to_dict()) == ["name", "activities"]


class TestEachSetting:
    def test_timeout(self):
        workflow = Workflow(
            name="w", activities=[step("a")], settings=WorkflowSettings(timeout=600)
        )
        assert served(workflow)["settings"] == {"timeout": 600}

    def test_max_retries(self):
        workflow = Workflow(
            name="w", activities=[step("a")], settings=WorkflowSettings(max_retries=0)
        )
        # 0 is a setting (one try and no more), not the absence of one
        assert served(workflow)["settings"] == {"max_retries": 0}

    def test_budget(self):
        workflow = Workflow(
            name="w",
            activities=[step("a")],
            settings=WorkflowSettings(
                budget=BudgetSettings(limit=2.5, action=BudgetAction.CONTINUE)
            ),
        )
        assert served(workflow)["settings"] == {
            "budget": {"limit": 2.5, "action": "continue"}
        }

    def test_success_all_of(self):
        a, b = step("a"), step("b")
        workflow = Workflow(
            name="w",
            activities=[a, b],
            settings=WorkflowSettings(success=SuccessSettings(all_of=[b])),
        )
        assert served(workflow)["settings"] == {"success": {"all_of": ["b"]}}

    def test_success_any_of(self):
        a, b = step("a"), step("b")
        workflow = Workflow(
            name="w",
            activities=[a, b],
            settings=WorkflowSettings(success=SuccessSettings(any_of=[a, "b"])),
        )
        assert served(workflow)["settings"] == {"success": {"any_of": ["a", "b"]}}

    def test_every_setting_together(self):
        a, b = step("a"), step("b")
        workflow = Workflow(
            name="w",
            activities=[a, b],
            settings=WorkflowSettings(
                timeout=600,
                max_retries=2,
                budget=BudgetSettings(limit=1.0),
                success=SuccessSettings(all_of=[a], any_of=[a, b]),
            ),
        )
        definition = served(workflow)
        assert definition["settings"] == {
            "timeout": 600,
            "max_retries": 2,
            "budget": {"limit": 1.0, "action": "abort"},
            "success": {"all_of": ["a"], "any_of": ["a", "b"]},
        }
        # Settings are written before the activities, as a definition reads
        assert list(definition) == ["name", "settings", "activities"]

    def test_settings_from_a_dict(self):
        workflow = Workflow(
            name="w",
            activities=[step("a")],
            settings={"timeout": 30, "success": {"all_of": ["a"]}},
        )
        assert served(workflow)["settings"] == {
            "timeout": 30,
            "success": {"all_of": ["a"]},
        }

    def test_settings_can_be_assigned(self):
        workflow = Workflow(name="w", activities=[step("a")])
        workflow.settings.timeout = 45
        assert served(workflow)["settings"] == {"timeout": 45}


class TestChecks:
    """What the server checks, checked before the definition is sent."""

    @pytest.mark.parametrize("field", ["timeout", "max_retries"])
    @pytest.mark.parametrize("value", [-1, 1.5])
    def test_counts_are_whole_and_not_negative(self, field, value):
        with pytest.raises(ValueError):
            WorkflowSettings(**{field: value})

    def test_success_needs_one_of_the_two(self):
        with pytest.raises(ValueError, match="give `all_of`, `any_of` or both"):
            SuccessSettings()

    @pytest.mark.parametrize("field", ["all_of", "any_of"])
    def test_a_list_that_is_given_is_not_empty(self, field):
        with pytest.raises(ValueError, match=f"`{field}` must name at least one"):
            SuccessSettings(**{field: []})

    def test_a_list_cannot_be_emptied_afterwards(self):
        success = SuccessSettings(all_of=["a"])
        with pytest.raises(ValueError, match="`all_of` must name at least one"):
            success.all_of = []

    @pytest.mark.parametrize("field", ["all_of", "any_of"])
    def test_every_name_is_an_activity_of_the_workflow(self, field):
        workflow = Workflow(
            name="w",
            activities=[step("a")],
            settings=WorkflowSettings(success=SuccessSettings(**{field: ["a", "b"]})),
        )
        with pytest.raises(
            ValueError,
            match=f"settings.success.{field} of workflow 'w' names `b`, "
            "which is not an activity of this workflow",
        ):
            workflow.to_dict()
        with pytest.raises(ValueError, match="not an activity"):
            workflow.to_yaml()

    def test_several_unknown_names_are_all_reported(self):
        workflow = Workflow(
            name="w",
            activities=[step("a")],
            settings=WorkflowSettings(success=SuccessSettings(all_of=["x", "y"])),
        )
        with pytest.raises(
            ValueError, match="names `x`, `y`, which are not activities"
        ):
            workflow.to_dict()

    def test_names_are_checked_when_the_definition_is_written(self):
        """An activity added after the workflow was made counts."""
        workflow = Workflow(
            name="w",
            settings=WorkflowSettings(success=SuccessSettings(all_of=["late"])),
        )
        workflow.activities.append(step("late"))
        assert served(workflow)["settings"] == {"success": {"all_of": ["late"]}}

    def test_a_name_must_be_a_key(self):
        with pytest.raises(ValueError):
            SuccessSettings(all_of=["not a key"])


class TestFallback:
    """`Activity.failed` with `settings.success`: a way still to succeed."""

    def test_a_fallback_with_success_is_a_definition_the_server_reads(self):
        best = step("best")
        fallback = step("fallback", depends_on=[Dependency.on(best, best.failed)])
        workflow = Workflow(
            name="answer",
            activities=[best, fallback],
            # Either answer makes the workflow a success
            settings=WorkflowSettings(success=SuccessSettings(any_of=[best, fallback])),
        )
        definition = served(workflow)
        assert definition["settings"] == {"success": {"any_of": ["best", "fallback"]}}
        assert definition["activities"][1]["depends_on"] == [
            {
                "activity_key": "best",
                "conditions": ["{{ best.status == 'failed' }}"],
            }
        ]

    def test_the_docstring_of_failed_names_the_setting(self):
        doc = Activity.failed.__doc__
        assert "settings.success" in doc
        assert "fallback" in doc
