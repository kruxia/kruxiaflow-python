"""Tests for kruxiaflow.models module."""

import pytest
import yaml

from kruxiaflow.models import (
    Activity,
    ActivitySettings,
    ActivityStatus,
    BackoffStrategy,
    BudgetAction,
    BudgetSettings,
    CacheSettings,
    Dependency,
    RetrySettings,
    ScriptActivity,
    Workflow,
    script,
)

from .server_shape import assert_server_shape


class TestRetrySettings:
    """Tests for RetrySettings model."""

    def test_default_values(self):
        settings = RetrySettings()
        assert settings.max_attempts == 3
        assert settings.strategy == BackoffStrategy.EXPONENTIAL

    def test_custom_values(self):
        settings = RetrySettings(
            max_attempts=5,
            strategy=BackoffStrategy.FIXED,
            base_seconds=1.0,
            factor=2.0,
            max_seconds=60.0,
        )
        assert settings.max_attempts == 5
        assert settings.strategy == BackoffStrategy.FIXED
        assert settings.base_seconds == 1.0
        assert settings.factor == 2.0
        assert settings.max_seconds == 60.0

    @pytest.mark.parametrize("field", ["base_seconds", "max_seconds"])
    @pytest.mark.parametrize("value", [1.5, -1, 2**64])
    def test_invalid_retry_seconds(self, field, value):
        with pytest.raises(ValueError, match="server counts whole seconds"):
            RetrySettings(**{field: value})


class TestCacheSettings:
    """Tests for CacheSettings model."""

    def test_ttl(self):
        settings = CacheSettings(ttl=3600)
        assert settings.ttl == 3600
        assert settings.enabled is True
        assert settings.key is None

    def test_ttl_is_optional(self):
        """The server has a default TTL: `cache: true` alone is a definition."""
        settings = CacheSettings()
        assert settings.enabled is True
        assert settings.ttl is None

    def test_ttl_is_whole_seconds_from_zero(self):
        with pytest.raises(ValueError):
            CacheSettings(ttl=-1)
        with pytest.raises(ValueError):
            CacheSettings(ttl=1.5)

    def test_key_cannot_be_set(self):
        """The server works the cache key out itself; nothing maps to `key`."""
        with pytest.raises(ValueError, match="cache key cannot be set"):
            CacheSettings(ttl=3600, key="custom_key")
        settings = CacheSettings(ttl=3600)
        with pytest.raises(ValueError, match="cache key cannot be set"):
            settings.key = "custom_key"
        assert CacheSettings(ttl=3600, key=None).key is None


class TestBudgetSettings:
    """Tests for BudgetSettings model."""

    def test_default_action(self):
        settings = BudgetSettings(limit=10.0)
        assert settings.limit == 10.0
        assert settings.action == BudgetAction.ABORT

    def test_custom_action(self):
        settings = BudgetSettings(limit=5.0, action=BudgetAction.CONTINUE)
        assert settings.action == BudgetAction.CONTINUE


class TestActivitySettings:
    """Tests for ActivitySettings model."""

    def test_all_none_by_default(self):
        settings = ActivitySettings()
        assert settings.timeout_seconds is None
        assert settings.retry is None
        assert settings.cache is None
        assert settings.budget is None
        assert settings.delay is None
        assert settings.streaming is None

    def test_with_all_settings(self):
        settings = ActivitySettings(
            timeout_seconds=300,
            retry=RetrySettings(max_attempts=5),
            cache=CacheSettings(ttl=3600),
            budget=BudgetSettings(limit=1.0),
            delay="5s",
            streaming=True,
        )
        assert settings.timeout_seconds == 300
        assert settings.retry.max_attempts == 5
        assert settings.cache.ttl == 3600
        assert settings.budget.limit == 1.0
        assert settings.delay == "5s"
        assert settings.streaming is True


class TestDependency:
    """Tests for Dependency model."""

    def test_simple_dependency(self):
        dep = Dependency(activity_key="step1")
        assert dep.activity_key == "step1"
        assert dep.conditions == []

    def test_dependency_with_conditions(self):
        dep = Dependency(
            activity_key="step1",
            conditions=["{{ step1.status == 'completed' }}"],
        )
        assert dep.activity_key == "step1"
        assert len(dep.conditions) == 1

    def test_dependency_on_from_string(self):
        dep = Dependency.on("step1")
        assert dep.activity_key == "step1"
        assert dep.conditions == []

    def test_dependency_on_from_activity(self):
        activity = Activity(key="step1", activity_name="echo")
        dep = Dependency.on(activity)
        assert dep.activity_key == "step1"

    def test_dependency_on_with_conditions(self):
        activity = Activity(key="step1", activity_name="echo")
        dep = Dependency.on(activity, activity["status"] == "success")
        assert dep.activity_key == "step1"
        assert len(dep.conditions) == 1
        assert "step1.status == 'success'" in dep.conditions[0]


class TestActivity:
    """Tests for Activity model."""

    def test_minimal_activity(self):
        activity = Activity(key="test", activity_name="echo")
        assert activity.key == "test"
        assert activity.worker == "std"
        assert activity.activity_name == "echo"
        assert activity.parameters == {}
        assert activity.depends_on == []

    def test_full_activity(self):
        activity = Activity(
            key="fetch",
            worker="std",
            activity_name="http_request",
            parameters={"url": "https://example.com"},
            settings=ActivitySettings(timeout_seconds=60),
            depends_on=["step1"],
        )
        assert activity.key == "fetch"
        assert activity.worker == "std"
        assert activity.activity_name == "http_request"
        assert activity.parameters["url"] == "https://example.com"
        assert activity.settings.timeout_seconds == 60
        assert "step1" in activity.depends_on


class TestActivityDeclarativeConstruction:
    """Tests for Activity declarative construction."""

    def test_with_all_parameters(self):
        activity = Activity(
            key="test",
            worker="std",
            activity_name="echo",
            parameters={"url": "https://example.com", "method": "GET"},
        )
        assert activity.parameters["url"] == "https://example.com"
        assert activity.parameters["method"] == "GET"

    def test_with_settings(self):
        activity = Activity(
            key="test",
            activity_name="echo",
            settings=ActivitySettings(
                timeout_seconds=300,
                retry=RetrySettings(max_attempts=5, strategy=BackoffStrategy.FIXED),
                cache=CacheSettings(ttl=3600),
                budget=BudgetSettings(limit=10.0),
                delay="5s",
                streaming=True,
            ),
        )
        assert activity.settings.timeout_seconds == 300
        assert activity.settings.retry.max_attempts == 5
        assert activity.settings.retry.strategy == BackoffStrategy.FIXED
        assert activity.settings.cache.ttl == 3600
        assert activity.settings.budget.limit == 10.0
        assert activity.settings.budget.action == BudgetAction.ABORT
        assert activity.settings.delay == "5s"
        assert activity.settings.streaming is True

    def test_with_dependencies_from_strings(self):
        activity = Activity(
            key="test",
            activity_name="echo",
            depends_on=["step1", "step2"],
        )
        assert "step1" in activity.depends_on
        assert "step2" in activity.depends_on

    def test_with_dependencies_from_dependency_objects(self):
        dep = Dependency(activity_key="step1", conditions=["{{ step1.ok }} == true"])
        activity = Activity(
            key="test",
            activity_name="echo",
            depends_on=[dep],
        )
        assert len(activity.depends_on) == 1
        assert isinstance(activity.depends_on[0], Dependency)

    def test_with_dependencies_mixed(self):
        dep = Dependency(activity_key="step2", conditions=["condition"])
        activity = Activity(
            key="test",
            activity_name="echo",
            depends_on=["step1", dep, "step3"],
        )
        assert len(activity.depends_on) == 3


class TestActivityOutputReference:
    """Tests for Activity output reference via subscript."""

    def test_getitem_returns_output_ref(self):
        from kruxiaflow.expressions import OutputRef

        activity = Activity(key="analyze", activity_name="sentiment")
        ref = activity["sentiment"]
        assert isinstance(ref, OutputRef)

    def test_output_ref_string(self):
        activity = Activity(key="analyze", activity_name="sentiment")
        ref = activity["sentiment"]
        assert str(ref) == "{{analyze.sentiment}}"

    def test_output_ref_nested_path(self):
        activity = Activity(key="fetch", activity_name="http_request")
        ref = activity["response.body.data"]
        assert str(ref) == "{{fetch.response.body.data}}"

    def test_failed_property(self):
        activity = Activity(key="process", activity_name="echo")
        assert "process.status == 'failed'" in activity.failed

    def test_succeeded_property(self):
        # The server's status for an activity that succeeded is `completed`;
        # it has no `succeeded`
        activity = Activity(key="process", activity_name="echo")
        assert activity.succeeded == "{{ process.status == 'completed' }}"

    def test_failed_property_is_the_whole_condition(self):
        activity = Activity(key="process", activity_name="echo")
        assert activity.failed == "{{ process.status == 'failed' }}"

    def test_status_helpers_name_statuses_the_server_has(self):
        """Every helper compares with one of the server's activity statuses."""
        activity = Activity(key="process", activity_name="echo")
        server_statuses = {
            "not_scheduled",
            "pending",
            "running",
            "completed",
            "failed",
            "skipped",
        }
        assert {status.value for status in ActivityStatus} == server_statuses
        for condition in (activity.failed, activity.succeeded):
            compared_with = condition.split("'")[1]
            assert compared_with in server_statuses

    @pytest.mark.parametrize("status", list(ActivityStatus))
    def test_status_is_for_each_status(self, status):
        activity = Activity(key="process", activity_name="echo")
        expected = f"{{{{ process.status == '{status.value}' }}}}"
        assert activity.status_is(status) == expected
        assert activity.status_is(status.value) == expected

    def test_status_is_refuses_a_status_the_server_does_not_have(self):
        activity = Activity(key="process", activity_name="echo")
        with pytest.raises(ValueError, match="'succeeded' is not an activity status"):
            activity.status_is("succeeded")

    def test_succeeded_in_a_dependency(self):
        process = Activity(key="process", activity_name="echo")
        next_step = Activity(
            key="next_step",
            activity_name="echo",
            depends_on=[Dependency.on(process, process.succeeded)],
        )
        assert next_step.to_dict()["depends_on"] == [
            {
                "activity_key": "process",
                "conditions": ["{{ process.status == 'completed' }}"],
            }
        ]


class TestActivitySerialization:
    """Tests for Activity.to_dict() serialization."""

    def test_minimal_activity_to_dict(self):
        activity = Activity(key="test", activity_name="echo")
        d = activity.to_dict()
        assert d["key"] == "test"
        assert d["worker"] == "std"
        assert d["activity_name"] == "echo"
        assert "parameters" not in d
        assert "settings" not in d
        assert "depends_on" not in d

    def test_activity_with_parameters_to_dict(self):
        activity = Activity(
            key="test",
            activity_name="echo",
            parameters={"url": "https://example.com"},
        )
        d = activity.to_dict()
        assert d["parameters"]["url"] == "https://example.com"

    def test_activity_with_settings_to_dict(self):
        activity = Activity(
            key="test",
            activity_name="echo",
            settings=ActivitySettings(
                timeout_seconds=300,
                retry=RetrySettings(max_attempts=5, strategy=BackoffStrategy.FIXED),
            ),
        )
        d = activity.to_dict()
        assert d["settings"]["timeout_seconds"] == 300
        assert d["settings"]["retry"]["max_attempts"] == 5
        assert d["settings"]["retry"]["strategy"] == "fixed"

    def test_activity_with_simple_dependencies_to_dict(self):
        activity = Activity(
            key="test",
            activity_name="echo",
            depends_on=["step1", "step2"],
        )
        d = activity.to_dict()
        assert d["depends_on"] == ["step1", "step2"]

    def test_activity_with_conditional_dependency_to_dict(self):
        dep = Dependency(activity_key="step1", conditions=["{{ step1.ok }} == true"])
        activity = Activity(
            key="test",
            activity_name="echo",
            depends_on=[dep],
        )
        d = activity.to_dict()
        assert len(d["depends_on"]) == 1
        assert d["depends_on"][0]["activity_key"] == "step1"
        assert d["depends_on"][0]["conditions"] == ["{{ step1.ok }} == true"]

    def test_activity_with_dependency_object_no_conditions_to_dict(self):
        """Dependency object without conditions should serialize to string."""
        dep = Dependency(activity_key="step1")
        activity = Activity(
            key="test",
            activity_name="echo",
            depends_on=[dep],
        )
        d = activity.to_dict()
        assert d["depends_on"] == ["step1"]

    def test_activity_with_full_retry_settings_to_dict(self):
        """Test retry settings with all optional fields."""
        activity = Activity(
            key="test",
            activity_name="echo",
            settings=ActivitySettings(
                retry=RetrySettings(
                    max_attempts=5,
                    strategy=BackoffStrategy.EXPONENTIAL,
                    base_seconds=1.0,
                    factor=2.0,
                    max_seconds=60.0,
                ),
            ),
        )
        d = activity.to_dict()
        retry = d["settings"]["retry"]
        assert retry["max_attempts"] == 5
        assert retry["strategy"] == "exponential"
        workflow = Workflow(name="probe", activities=[activity])
        serialized = yaml.safe_load(workflow.to_yaml())["activities"][0]["settings"][
            "retry"
        ]
        assert type(serialized["base_seconds"]) is int
        assert type(serialized["max_seconds"]) is int
        assert type(serialized["factor"]) is float
        assert retry["base_seconds"] == 1
        assert retry["factor"] == 2.0
        assert retry["max_seconds"] == 60

    def test_activity_with_scheduled_for_to_dict(self):
        """Test scheduled_for setting serialization."""
        activity = Activity(
            key="test",
            activity_name="echo",
            settings=ActivitySettings(scheduled_for="2024-01-01T00:00:00Z"),
        )
        d = activity.to_dict()
        assert d["settings"]["scheduled_for"] == "2024-01-01T00:00:00Z"

    def test_activity_with_iteration_scoped_to_dict(self):
        """Test iteration_scoped setting serialization."""
        activity = Activity(
            key="test",
            activity_name="echo",
            settings=ActivitySettings(iteration_scoped=True),
        )
        d = activity.to_dict()
        # On the activity, beside `settings`, where the server reads it
        assert d["iteration_scoped"] is True
        assert "settings" not in d


class TestSettingsWhereTheServerReadsThem:
    """`iteration_scoped`, `streaming` and `cache` as the server has them (#6)."""

    @staticmethod
    def served(activity: Activity) -> dict:
        """The activity as the server receives it, checked against its shape."""
        definition = yaml.safe_load(
            Workflow(name="probe", activities=[activity]).to_yaml()
        )
        assert_server_shape(definition)
        return definition["activities"][0]

    @pytest.mark.parametrize("flag", ["iteration_scoped", "streaming"])
    @pytest.mark.parametrize("value", [True, False])
    def test_flag_given_on_the_activity(self, flag, value):
        activity = Activity(key="a", activity_name="echo", **{flag: value})
        served = self.served(activity)
        assert served[flag] is value
        assert "settings" not in served

    @pytest.mark.parametrize("flag", ["iteration_scoped", "streaming"])
    @pytest.mark.parametrize("value", [True, False])
    def test_flag_given_in_settings_is_written_on_the_activity(self, flag, value):
        activity = Activity(
            key="a", activity_name="echo", settings=ActivitySettings(**{flag: value})
        )
        served = self.served(activity)
        assert served[flag] is value
        assert "settings" not in served

    @pytest.mark.parametrize("flag", ["iteration_scoped", "streaming"])
    def test_flag_not_given_is_not_written(self, flag):
        served = self.served(Activity(key="a", activity_name="echo"))
        assert flag not in served

    @pytest.mark.parametrize("flag", ["iteration_scoped", "streaming"])
    def test_flag_given_twice_the_same(self, flag):
        activity = Activity(
            key="a",
            activity_name="echo",
            settings=ActivitySettings(**{flag: True}),
            **{flag: True},
        )
        assert self.served(activity)[flag] is True

    @pytest.mark.parametrize("flag", ["iteration_scoped", "streaming"])
    def test_flag_given_twice_and_differing_is_refused(self, flag):
        activity = Activity(
            key="a",
            activity_name="echo",
            settings=ActivitySettings(**{flag: False}),
            **{flag: True},
        )
        with pytest.raises(ValueError, match=f"{flag}=True and settings.{flag}=False"):
            activity.to_dict()

    def test_settings_stay_beside_the_flags(self):
        activity = Activity(
            key="a",
            activity_name="echo",
            streaming=True,
            settings=ActivitySettings(timeout_seconds=30, iteration_scoped=True),
        )
        served = self.served(activity)
        assert served["settings"] == {"timeout_seconds": 30}
        assert served["streaming"] is True
        assert served["iteration_scoped"] is True

    def test_cache_with_ttl(self):
        activity = Activity(
            key="a",
            activity_name="echo",
            settings=ActivitySettings(cache=CacheSettings(ttl=3600)),
        )
        assert self.served(activity)["settings"] == {"cache": True, "cache_ttl": 3600}

    def test_cache_without_ttl(self):
        for cache in (True, CacheSettings()):
            activity = Activity(
                key="a", activity_name="echo", settings=ActivitySettings(cache=cache)
            )
            assert self.served(activity)["settings"] == {"cache": True}

    def test_cache_turned_off(self):
        for cache in (False, CacheSettings(enabled=False)):
            activity = Activity(
                key="a", activity_name="echo", settings=ActivitySettings(cache=cache)
            )
            assert self.served(activity)["settings"] == {"cache": False}

    def test_cache_from_a_dict(self):
        activity = Activity(
            key="a", activity_name="echo", settings={"cache": {"ttl": 60}}
        )
        assert self.served(activity)["settings"] == {"cache": True, "cache_ttl": 60}


class TestWorkflow:
    """Tests for Workflow model."""

    def test_minimal_workflow(self):
        wf = Workflow(name="test")
        assert wf.name == "test"
        assert wf.activities == []

    def test_workflow_with_activities(self):
        activity1 = Activity(key="step1", activity_name="echo")
        activity2 = Activity(key="step2", activity_name="echo")
        wf = Workflow(
            name="test",
            activities=[activity1, activity2],
        )
        assert wf.name == "test"
        assert len(wf.activities) == 2
        assert wf.activities[0].key == "step1"
        assert wf.activities[1].key == "step2"


class TestWorkflowSerialization:
    """Tests for Workflow serialization."""

    def test_minimal_workflow_to_dict(self):
        wf = Workflow(name="test")
        d = wf.to_dict()
        assert d["name"] == "test"
        assert d["activities"] == []

    def test_workflow_with_activities_to_dict(self):
        activity = Activity(key="step1", activity_name="echo")
        wf = Workflow(name="test", activities=[activity])
        d = wf.to_dict()
        assert len(d["activities"]) == 1
        assert d["activities"][0]["key"] == "step1"

    def test_workflow_to_yaml(self):
        activity = Activity(key="step1", activity_name="echo")
        wf = Workflow(name="test", activities=[activity])
        yaml_str = wf.to_yaml()
        assert "name: test" in yaml_str
        assert "step1" in yaml_str

    def test_workflow_to_json(self):
        wf = Workflow(name="test")
        json_dict = wf.to_json()
        assert json_dict["name"] == "test"


class TestScriptActivity:
    """Tests for ScriptActivity decorator functionality."""

    def test_from_function_basic(self):
        """Test basic function decoration."""

        @ScriptActivity.from_function()
        async def my_task():
            return {"result": "done"}

        assert isinstance(my_task, Activity)
        assert my_task.key == "my_task"
        assert my_task.worker == "py-std"
        assert my_task.activity_name == "script"
        assert "script" in my_task.parameters

    def test_from_function_with_params(self):
        """Test function decoration with parameters."""

        @ScriptActivity.from_function(
            key="custom_key",
            worker="py-data",
            inputs={"url": "https://api.example.com"},
        )
        async def fetch_data(url):
            import httpx

            async with httpx.AsyncClient() as client:
                response = await client.get(url)
                return {"data": response.json()}

        assert isinstance(fetch_data, Activity)
        assert fetch_data.key == "custom_key"
        assert fetch_data.worker == "py-data"
        assert fetch_data.parameters["inputs"]["url"] == "https://api.example.com"

    def test_from_function_with_depends_on(self):
        """Test function decoration with dependencies."""

        @ScriptActivity.from_function(depends_on=["task1", "task2"])
        async def dependent_task():
            return {"status": "ok"}

        assert isinstance(dependent_task, Activity)
        assert dependent_task.depends_on == ["task1", "task2"]

    def test_from_function_explicit_key(self):
        """Test that explicit key parameter is used when provided."""

        @ScriptActivity.from_function(key="explicit_name")
        async def my_function():
            return {"result": "ok"}

        assert my_function.key == "explicit_name"


class TestScriptHelper:
    """Tests for script() helper function."""

    def test_script_async_function(self):
        """Test script generation for async function."""

        async def process_data(records):
            import pandas as pd

            df = pd.DataFrame(records)
            return {"count": len(df)}

        result = script(process_data)
        assert "async def process_data" in result
        assert "records = INPUT.get('records')" in result
        assert "OUTPUT = await process_data(records)" in result

    def test_script_sync_function(self):
        """Test script generation for sync function."""

        def calculate(x, y):
            return {"sum": x + y}

        result = script(calculate)
        assert "def calculate" in result
        assert "x = INPUT.get('x')" in result
        assert "y = INPUT.get('y')" in result
        assert "OUTPUT = calculate(x, y)" in result

    def test_script_no_params(self):
        """Test script generation for function with no parameters."""

        async def get_timestamp():
            from datetime import datetime

            return {"timestamp": datetime.now().isoformat()}

        result = script(get_timestamp)
        assert "async def get_timestamp" in result
        assert "OUTPUT = await get_timestamp()" in result
        assert "INPUT.get" not in result
