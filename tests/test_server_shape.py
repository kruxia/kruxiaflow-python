"""The shape check fails where the server refuses a definition."""

import pytest

from .server_shape import assert_server_shape


def definition(activity: dict, **top) -> dict:
    return {
        "name": "probe",
        "activities": [
            {"key": "a", "worker": "std", "activity_name": "echo", **activity}
        ],
        **top,
    }


def test_a_plain_definition_passes():
    assert_server_shape(definition({"parameters": {"message": "hi"}}))


def test_everything_the_sdk_writes_passes():
    assert_server_shape(
        definition(
            {
                "parameters": {"anything": {"goes": [1, 2.5, "here"]}},
                "settings": {
                    "timeout_seconds": 30,
                    "retry": {
                        "max_attempts": 3,
                        "strategy": "exponential",
                        "base_seconds": 2,
                        "factor": 1.5,
                        "max_seconds": 60,
                    },
                    "budget": {"limit": 0.5, "action": "abort"},
                    "cache": True,
                    "cache_ttl": 3600,
                    "delay": "5s",
                    "scheduled_for": "2026-01-01T00:00:00Z",
                },
                "iteration_scoped": True,
                "streaming": False,
                "depends_on": [
                    "b",
                    {"activity_key": "c", "conditions": ["{{ c.status == 'failed' }}"]},
                ],
                "outputs": ["result", {"name": "report", "type": "file"}],
            }
        )
    )


@pytest.mark.parametrize(
    ("activity", "refused"),
    [
        # The three shapes of #6, as the SDK wrote them
        ({"settings": {"iteration_scoped": True}}, "iteration_scoped"),
        ({"settings": {"streaming": True}}, "streaming"),
        ({"settings": {"cache": {"enabled": True, "ttl": 3600}}}, "settings.cache"),
        # #7: whole seconds
        ({"settings": {"retry": {"base_seconds": 2.0}}}, "retry.base_seconds"),
        ({"settings": {"retry": {"max_seconds": 60.0}}}, "retry.max_seconds"),
        ({"settings": {"timeout_seconds": 1.5}}, "timeout_seconds"),
        ({"settings": {"cache_ttl": -1}}, "cache_ttl"),
        # Keys a definition does not have
        ({"max_retries": 3}, "max_retries"),
        ({"settings": {"timeout": 30}}, "timeout"),
        ({"settings": {"retry": {"attempts": 3}}}, "attempts"),
        ({"settings": {"retry": {"strategy": "linear"}}}, "strategy"),
        ({"settings": {"budget": {"limit": "0.5"}}}, "budget.limit"),
        ({"settings": {"budget": {"action": "stop"}}}, "budget.action"),
        ({"depends_on": [{"activity": "b"}]}, "activity"),
        ({"outputs": [{"name": "r", "kind": "file"}]}, "kind"),
        ({"iteration_scoped": "yes"}, "iteration_scoped"),
    ],
)
def test_what_the_server_refuses_fails(activity, refused):
    with pytest.raises(AssertionError, match=refused):
        assert_server_shape(definition(activity))


@pytest.mark.parametrize(
    ("top", "refused"),
    [
        ({"description": "a workflow"}, "description"),
        ({"version": "1"}, "version"),
        ({"settings": {"timeout_seconds": 30}}, "timeout_seconds"),
        ({"settings": {"timeout": 1.5}}, "settings.timeout"),
        ({"settings": {"success": {"none_of": ["a"]}}}, "none_of"),
        ({"settings": {"success": {"all_of": "a"}}}, "all_of"),
        ({"settings": {"budget": {"max": 1}}}, "max"),
    ],
)
def test_what_the_server_refuses_in_a_workflow_fails(top, refused):
    with pytest.raises(AssertionError, match=refused):
        assert_server_shape(definition({}, **top))


def test_workflow_settings_pass():
    assert_server_shape(
        definition(
            {},
            settings={
                "timeout": 600,
                "max_retries": 2,
                "budget": {"limit": 5, "action": "continue"},
                "success": {"all_of": ["a"], "any_of": ["a"]},
            },
        )
    )
