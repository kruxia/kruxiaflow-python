"""What a workflow definition looks like to the Kruxia Flow server.

The server refuses a definition with a key it doesn't have, or a value of the
wrong type, when the definition is deployed. The tests check what the SDK
writes against this description, so that they fail where the server would, and
not against the SDK's own output.

Taken from the server at v0.16.1 (`core/src/workflow/definition.rs`:
`WorkflowDefinition`, `WorkflowSettings`, `ActivityDefinition`,
`ActivitySettings`, `RetryPolicy`, `BudgetSettings`, and the key lists beside
them). Keys the SDK has no way to write yet are listed too, so the list reads
as the server's.
"""

from __future__ import annotations

from typing import Any

DEFINITION_KEYS = {"name", "activities", "settings"}
WORKFLOW_SETTINGS_KEYS = {"timeout", "max_retries", "budget", "success"}
SUCCESS_KEYS = {"all_of", "any_of"}
ACTIVITY_KEYS = {
    "key",
    "worker",
    "activity_name",
    "parameters",
    "outputs",
    "depends_on",
    "dependency_of",
    "settings",
    "iteration_scoped",
    "iteration_limit",
    "streaming",
}
# `streaming` is not among them: the server refuses it under `settings`
ACTIVITY_SETTINGS_KEYS = {
    "timeout_seconds",
    "retry",
    "budget",
    "cache",
    "cache_ttl",
    "iteration_limit",
    "delay",
    "scheduled_for",
    "wait_for_signal",
}
RETRY_KEYS = {"max_attempts", "strategy", "base_seconds", "factor", "max_seconds"}
BUDGET_KEYS = {"limit", "action"}
RELATIONSHIP_KEYS = {"activity_key", "conditions"}
OUTPUT_KEYS = {"name", "type"}

BACKOFF_STRATEGIES = {"exponential", "fixed"}
BUDGET_ACTIONS = {"abort", "continue"}
OUTPUT_TYPES = {"value", "file", "folder"}


def _keys(where: str, value: Any, allowed: set[str]) -> None:
    assert isinstance(value, dict), f"{where}: expected a map, got {value!r}"
    unknown = set(value) - allowed
    assert not unknown, f"{where}: the server has no key {sorted(unknown)}"


def _whole(where: str, value: Any) -> None:
    """A count the server reads as an unsigned integer."""
    assert type(value) is int, f"{where}: expected a whole number, got {value!r}"
    assert value >= 0, f"{where}: expected 0 or more, got {value!r}"


def _number(where: str, value: Any) -> None:
    assert type(value) in (int, float), f"{where}: expected a number, got {value!r}"


def _boolean(where: str, value: Any) -> None:
    assert type(value) is bool, f"{where}: expected true or false, got {value!r}"


def _text(where: str, value: Any) -> None:
    assert isinstance(value, str), f"{where}: expected text, got {value!r}"


def _budget(where: str, value: Any) -> None:
    _keys(where, value, BUDGET_KEYS)
    if "limit" in value:
        _number(f"{where}.limit", value["limit"])
    if "action" in value:
        assert value["action"] in BUDGET_ACTIONS, f"{where}.action: {value['action']!r}"


def _names(where: str, value: Any) -> None:
    assert isinstance(value, list), f"{where}: expected a list, got {value!r}"
    for name in value:
        _text(where, name)


def _activity_settings(where: str, value: Any) -> None:
    _keys(where, value, ACTIVITY_SETTINGS_KEYS)
    for key in ("timeout_seconds", "cache_ttl", "iteration_limit"):
        if key in value:
            _whole(f"{where}.{key}", value[key])
    if "cache" in value:
        _boolean(f"{where}.cache", value["cache"])
    for key in ("delay", "scheduled_for"):
        if key in value:
            _text(f"{where}.{key}", value[key])
    if "budget" in value:
        _budget(f"{where}.budget", value["budget"])
    if "retry" in value:
        retry = value["retry"]
        _keys(f"{where}.retry", retry, RETRY_KEYS)
        for key in ("max_attempts", "base_seconds", "max_seconds"):
            if key in retry:
                _whole(f"{where}.retry.{key}", retry[key])
        if "factor" in retry:
            _number(f"{where}.retry.factor", retry["factor"])
        if "strategy" in retry:
            assert retry["strategy"] in BACKOFF_STRATEGIES, (
                f"{where}.retry.strategy: {retry['strategy']!r}"
            )


def _activity(where: str, value: Any) -> None:
    _keys(where, value, ACTIVITY_KEYS)
    for key in ("key", "worker", "activity_name"):
        if key in value:
            _text(f"{where}.{key}", value[key])
    if "parameters" in value:
        # An activity's parameters are its own business; the server does not
        # look inside them
        assert isinstance(value["parameters"], dict), f"{where}.parameters"
    if "iteration_scoped" in value:
        _boolean(f"{where}.iteration_scoped", value["iteration_scoped"])
    if "streaming" in value:
        _boolean(f"{where}.streaming", value["streaming"])
    if "iteration_limit" in value:
        _whole(f"{where}.iteration_limit", value["iteration_limit"])
    if "settings" in value:
        _activity_settings(f"{where}.settings", value["settings"])
    for key in ("depends_on", "dependency_of"):
        for index, relationship in enumerate(value.get(key, [])):
            at = f"{where}.{key}[{index}]"
            if isinstance(relationship, str):
                continue
            _keys(at, relationship, RELATIONSHIP_KEYS)
            _text(f"{at}.activity_key", relationship.get("activity_key"))
            _names(f"{at}.conditions", relationship.get("conditions", []))
    for index, output in enumerate(value.get("outputs", [])):
        at = f"{where}.outputs[{index}]"
        if isinstance(output, str):
            continue
        _keys(at, output, OUTPUT_KEYS)
        _text(f"{at}.name", output.get("name"))
        assert output.get("type", "value") in OUTPUT_TYPES, f"{at}.type"


def assert_server_shape(definition: Any) -> None:
    """Fail if the server would not read `definition` as it is written.

    `definition` is a definition as the server receives it: the YAML a
    `Workflow` writes, parsed. Checking the parsed YAML, and not `to_dict()`,
    also catches a value that changes type on its way to YAML.
    """
    _keys("definition", definition, DEFINITION_KEYS)
    _text("definition.name", definition.get("name"))
    if "settings" in definition:
        settings = definition["settings"]
        _keys("settings", settings, WORKFLOW_SETTINGS_KEYS)
        for key in ("timeout", "max_retries"):
            if key in settings:
                _whole(f"settings.{key}", settings[key])
        if "budget" in settings:
            _budget("settings.budget", settings["budget"])
        if "success" in settings:
            _keys("settings.success", settings["success"], SUCCESS_KEYS)
            for key in SUCCESS_KEYS & set(settings["success"]):
                _names(f"settings.success.{key}", settings["success"][key])
    activities = definition.get("activities", [])
    assert isinstance(activities, list), "definition.activities: expected a list"
    for activity in activities:
        key = activity.get("key") if isinstance(activity, dict) else activity
        _activity(f"activity.{key}", activity)
