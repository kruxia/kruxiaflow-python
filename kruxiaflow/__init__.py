"""Kruxia Flow Python SDK.

A Python API for building and deploying workflows to Kruxia Flow.

Example:
    from kruxiaflow import (
        Activity, ActivitySettings, CacheSettings, Dependency, Input,
        KruxiaFlow, SecretRef, Workflow, workflow,
    )

    # A workflow input, given when the workflow is started
    user_text = Input("text")

    analyze = Activity(
        key="analyze_sentiment",
        worker="std",
        activity_name="llm_prompt",
        parameters={
            "model": "anthropic/claude-haiku-4-5-20251001",
            "prompt": f"Analyze sentiment: {user_text}",
            "max_tokens": 200,
        },
        outputs=["result"],
        settings=ActivitySettings(cache=CacheSettings(ttl=3600)),
    )

    # A condition on an output: save only a reply that has something in it
    save = Activity(
        key="save_results",
        worker="std",
        activity_name="postgres_query",
        parameters={
            "db_url": SecretRef("db_url"),
            "query": "INSERT INTO results VALUES ($1, $2)",
            "params": [user_text, analyze["result.content"]],
        },
        depends_on=[
            Dependency.on(analyze, analyze["result.usage.total_tokens"] > 0)
        ],
    )

    notify = Activity(
        key="notify",
        worker="std",
        activity_name="http_request",
        parameters={
            "method": "POST",
            "url": "https://example.com/hook",
            "body": {"workflow_id": workflow.id, "result": analyze["result.content"]},
        },
        depends_on=["save_results"],
    )

    wf = Workflow(name="sentiment_analysis", activities=[analyze, save, notify])

    # Deploy to server
    client = KruxiaFlow(api_url="http://localhost:8080")
    client.deploy(wf)
"""

from importlib.metadata import PackageNotFoundError, version

from .client import (
    AsyncKruxiaFlow,
    AuthenticationError,
    DeploymentError,
    DuplicateWorkflowError,
    KruxiaFlow,
    KruxiaFlowError,
    WorkflowAlreadyEndedError,
    WorkflowNotFoundError,
)
from .expressions import (
    # Logical types
    And,
    # Core expression types
    Comparison,
    # Utility types
    Contains,
    EnvRef,
    # Comparison types
    Eq,
    Expression,
    Ge,
    Gt,
    In,
    Input,
    IsNotNull,
    IsNull,
    Le,
    Literal,
    Lt,
    Ne,
    Not,
    Or,
    # Backward compatibility
    OutputComparison,
    OutputRef,
    SecretRef,
    WorkflowRef,
    # Helper functions
    and_,
    contains,
    in_,
    is_not_null,
    is_null,
    not_,
    or_,
    # Workflow metadata accessor
    workflow,
)
from .models import (
    Activity,
    ActivityOutputDefinition,
    ActivitySettings,
    ActivityStatus,
    BackoffStrategy,
    BudgetAction,
    BudgetSettings,
    CacheSettings,
    Dependency,
    OutputType,
    RetrySettings,
    ScriptActivity,
    SuccessSettings,
    Workflow,
    WorkflowSettings,
    script,
)

try:
    __version__ = version("kruxiaflow-python")
except PackageNotFoundError:
    __version__ = "0.0.0"

__all__ = [
    # Models
    "Activity",
    "ActivityOutputDefinition",
    "ActivitySettings",
    "ActivityStatus",
    # Expression types
    "And",
    # Client
    "AsyncKruxiaFlow",
    "AuthenticationError",
    "BackoffStrategy",
    "BudgetAction",
    "BudgetSettings",
    "CacheSettings",
    "Comparison",
    "Contains",
    "Dependency",
    "DeploymentError",
    "DuplicateWorkflowError",
    "EnvRef",
    "Eq",
    "Expression",
    "Ge",
    "Gt",
    "In",
    "Input",
    "IsNotNull",
    "IsNull",
    "KruxiaFlow",
    "KruxiaFlowError",
    "Le",
    "Literal",
    "Lt",
    "Ne",
    "Not",
    "Or",
    "OutputComparison",  # Backward compatibility
    "OutputRef",
    "OutputType",
    "RetrySettings",
    "ScriptActivity",
    "SecretRef",
    "SuccessSettings",
    "Workflow",
    "WorkflowAlreadyEndedError",
    "WorkflowNotFoundError",
    "WorkflowRef",
    "WorkflowSettings",
    # Version
    "__version__",
    # Helper functions
    "and_",
    "contains",
    "in_",
    "is_not_null",
    "is_null",
    "not_",
    "or_",
    # Script utilities
    "script",
    # Workflow metadata accessor
    "workflow",
]
