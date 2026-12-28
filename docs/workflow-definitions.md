# Workflow Definitions Guide

Build type-checked workflow definitions with the Python SDK.

## Overview

The Python SDK compiles workflow definitions to YAML at deployment time. This means:

- **No runtime Python dependency** - workflows execute the same as hand-written YAML
- **Full IDE support** - autocomplete, type checking, refactoring
- **Dynamic generation** - use loops, conditionals, and functions to build workflows

> **Context**: All code in this guide is for **workflow definitions** - Python code that describes WHAT activities to run and in what order. This code compiles to YAML and is deployed to the API server. The actual activity implementations run in [worker processes](custom-workers.md). See the [Quick Start](quickstart.md#architecture-overview) for an architecture diagram.

## Activities

Activities are the units of work in a workflow. In workflow definitions, you specify:
- **Which worker** should execute the activity
- **Which activity type** on that worker to call
- **Parameters** to pass to the activity

### Basic Activity

**File: `my_workflow.py`** (Workflow Definition)

```python
from kruxiaflow import Activity

fetch = Activity(
    key="fetch_data",
    worker="std",
    activity_name="http_request",
    parameters={
        "method": "GET",
        "url": "https://api.example.com/data",
    },
    outputs=["response"],
)
```

An activity is constructed with keyword arguments. It is a Pydantic model: a
required argument that is missing, or a value of the wrong type, is an error
where the activity is made. An argument name it doesn't know is ignored, so
check the spelling.

| Argument           | What it is                                                                  |
|--------------------|-----------------------------------------------------------------------------|
| `key`              | The activity's name in the workflow; other activities refer to it by this   |
| `worker`           | The worker that runs it (default `"std"`)                                   |
| `activity_name`    | Which of the worker's activities to run                                     |
| `parameters`       | The activity's parameters, a dict; values may be expressions                |
| `settings`         | Timeout, retry, cache, budget and scheduling (see below)                    |
| `depends_on`       | The activities that must finish first: keys, or `Dependency.on(...)`        |
| `outputs`          | The names of the outputs the activity produces                              |
| `streaming`        | Stream the activity's output as it is produced                              |
| `iteration_scoped` | Keep the activity's outputs per loop iteration                              |

### Activity Settings

```python
from kruxiaflow import (
    ActivitySettings,
    BudgetSettings,
    CacheSettings,
    RetrySettings,
)

summarize = Activity(
    key="summarize",
    worker="std",
    activity_name="llm_prompt",
    parameters={
        "model": "anthropic/claude-haiku-4-5-20251001",
        "prompt": f"Summarize: {fetch['response.body']}",
        "max_tokens": 500,
    },
    outputs=["result"],
    settings=ActivitySettings(
        timeout_seconds=300,  # 5 minute timeout
        retry=RetrySettings(max_attempts=3, base_seconds=2, max_seconds=60),
        cache=CacheSettings(ttl=3600),  # Cache for 1 hour
        budget=BudgetSettings(limit=1.00),  # Dollars; aborts when exceeded
    ),
    depends_on=["fetch_data"],
)
```

`settings` also takes a dict of the same shape:
`settings={"timeout_seconds": 300, "retry": {"max_attempts": 3}}`.

| Setting           | What it does                                                                                   |
|-------------------|------------------------------------------------------------------------------------------------|
| `timeout_seconds` | The activity's time limit, in seconds                                                          |
| `retry`           | `RetrySettings`: `max_attempts`, `strategy`, `base_seconds`, `factor`, `max_seconds`           |
| `cache`           | `CacheSettings(ttl=seconds)`, or `True` for the server's default TTL                           |
| `budget`          | `BudgetSettings`: `limit` in dollars, `action` (`abort` or `continue`)                         |
| `delay`           | Wait this long before the activity runs (for example `"30s"`)                                  |
| `scheduled_for`   | Run the activity at this time                                                                  |

Retry delays (`base_seconds`, `max_seconds`) and the cache TTL are whole
seconds. The server works out the cache key from the activity's name and its
parameters; it cannot be set.

## Dependencies

### Simple Dependencies

```python
step1 = Activity(key="step1", worker="std", activity_name="echo")

# step2 waits for step1
step2 = Activity(key="step2", worker="std", activity_name="echo", depends_on=["step1"])

# step3 waits for both step1 and step2 (fan-in)
step3 = Activity(
    key="step3",
    worker="std",
    activity_name="echo",
    depends_on=["step1", "step2"],
)
```

### Conditional Dependencies

Execute activities based on conditions. `Dependency.on` takes the activity
depended on and the conditions that must all hold; when they don't, the
dependent activity is skipped.

```python
from kruxiaflow import Dependency

classify = Activity(
    key="classify",
    worker="std",
    activity_name="echo",
    parameters={"confidence": 0.93, "category": "urgent"},
    outputs=["echo"],
)

# Only run if confidence > 0.8
notify = Activity(
    key="notify",
    worker="std",
    activity_name="http_request",
    parameters={"method": "POST", "url": "https://example.com/hook"},
    depends_on=[Dependency.on(classify, classify["echo.confidence"] > 0.8)],
)

# Combine conditions with & (AND) and | (OR)
escalate = Activity(
    key="escalate",
    worker="std",
    activity_name="http_request",
    parameters={"method": "POST", "url": "https://example.com/escalate"},
    depends_on=[
        Dependency.on(
            classify,
            (classify["echo.confidence"] > 0.8)
            & (classify["echo.category"] == "urgent"),
        )
    ],
)
```

`Activity.succeeded` and `Activity.failed` are conditions on how an activity
ended, and `Activity.status_is(...)` is the condition for any of the server's
statuses (`ActivityStatus`).

### Fallbacks: When an Activity Fails

A workflow fails at the moment its success can no longer be reached, and from
then on nothing is scheduled. Without a `success` setting, success means that
no activity failed, so the first activity to fail for good fails the workflow.

To carry on after a failure, say what success is with `settings.success` (see
[Workflow Settings](#workflow-settings)), and condition the fallback on the
failure with `Activity.failed`:

```python
from kruxiaflow import Activity, Dependency, SuccessSettings, Workflow, WorkflowSettings

best = Activity(
    key="best",
    worker="std",
    activity_name="llm_prompt",
    parameters={"model": "anthropic/claude-sonnet-4-5-20250929", "prompt": "..."},
)

# Runs only when `best` failed: another way for the workflow to succeed
fallback = Activity(
    key="fallback",
    worker="std",
    activity_name="llm_prompt",
    parameters={"model": "google/gemini-2.0-flash-lite", "prompt": "..."},
    depends_on=[Dependency.on(best, best.failed)],
)

workflow = Workflow(
    name="answer",
    activities=[best, fallback],
    # Either answer makes the workflow a success
    settings=WorkflowSettings(success=SuccessSettings(any_of=[best, fallback])),
)
```

- **The two go together.** A dependency that holds only when an activity
  failed can never apply if that failure fails the workflow. The server (0.15.0
  and later) refuses such a definition when it is deployed, which is every use
  of `Activity.failed` in a workflow with no `success` setting.
- **A fallback is a way still to succeed, not a reaction to the workflow's
  failure.** Nothing runs because a workflow failed: there is no failure
  handler and no cleanup step. A step that records or announces a failure does
  not belong in the workflow; the caller reads the workflow's status
  (`client.get_workflow(...)`) and acts on it.
- When `best` completes, `fallback` is skipped and the workflow still ends
  `completed`.

## Expressions

An expression stands for a value that is known only when the workflow runs.
It is written into the definition as a template (`{{ ... }}`) that the server
resolves. Use one as a parameter's whole value, where it keeps its type (a
number stays a number), or inside an f-string, where it becomes text.

### Input References

```python
from kruxiaflow import Input

# References to the workflow's inputs
user_id = Input("user_id")
# With a default, used when the workflow is started without this input
count = Input("count", default=10)

# Use in activity parameters
fetch_user = Activity(
    key="fetch_user",
    worker="std",
    activity_name="http_request",
    parameters={
        "method": "GET",
        "url": f"https://api.example.com/users/{user_id}",
        "query": {"limit": count},
    },
    outputs=["response"],
)
```

The inputs' values are given when the workflow is started
(`client.start_workflow(name, inputs={...})`).

- **`default`** is the value used when the workflow is started without the
  input. It is written into the reference
  (`{{(INPUT.count | default(10))}}`), and the server applies it. An input
  given as `null` is given, and stays `null`.
- **`type` and `required`** describe the input in your code. They are not sent
  to the server, which does not check them: an input that is not given, and
  has no default, resolves to nothing.

### Output References

Access outputs from previous activities with `activity["output.path"]`:

```python
# The whole output
process = Activity(
    key="process",
    worker="std",
    activity_name="echo",
    parameters={"data": fetch_user["response"]},
    depends_on=["fetch_user"],
)

# Nested path access
save_user = Activity(
    key="save_user",
    worker="std",
    activity_name="echo",
    parameters={
        "user_name": fetch_user["response.body.user.name"],
        "items": fetch_user["response.body.data.items"],
        "first_item": fetch_user["response.body.data.items[0]"],
    },
    depends_on=["fetch_user"],
)
```

### Comparison Operators

Output references support comparison operators:

```python
# Each is a condition for Dependency.on
condition1 = classify["echo.confidence"] > 0.8
condition2 = classify["echo.category"] == "urgent"
condition3 = classify["echo.error"] != None
condition4 = classify["echo.count"] >= 10

# Combine with logical operators
combined = (condition1 & condition2) | condition3
negated = ~condition1  # NOT
```

### Secret References

```python
from kruxiaflow import SecretRef

api_key = SecretRef("OPENAI_API_KEY")
db_url = SecretRef("db_url")

call_api = Activity(
    key="call_api",
    worker="std",
    activity_name="http_request",
    parameters={
        "method": "GET",
        "url": "https://api.example.com/models",
        "headers": {"Authorization": f"Bearer {api_key}"},
    },
)
```

### Workflow Metadata

```python
from kruxiaflow import workflow

log = Activity(
    key="log",
    worker="std",
    activity_name="echo",
    parameters={
        "workflow_id": workflow.id,
        "workflow_status": workflow.status,
    },
)
```

`workflow.id` and `workflow.status` are what the server provides. Any other
name (`workflow.name`, say) is an `AttributeError`.

### Environment Variables

The server does not read environment variables into a definition. `EnvRef` is
deprecated for that reason: it writes `${NAME}`, which an activity receives as
that text. Use `SecretRef` for a value the server holds, `Input` for a value
given at start, or `os.environ["NAME"]` to put the value, as it is where the
definition is built, into the definition.

### Helper Functions

```python
from kruxiaflow import and_, or_, not_, is_null, is_not_null, contains, in_

# Null checks: null, or not there at all
is_null(classify["echo.optional_field"])
is_not_null(classify["echo.required_field"])

# Contains (a substring, or an item of a list)
contains(classify["echo.text"], "error")

# In (list membership)
in_(classify["echo.category"], ["urgent", "high"])

# Combine expressions
and_(condition1, condition2, condition3)
or_(condition1, condition2)
not_(condition1)
```

## Workflows

### Basic Workflow

```python
from kruxiaflow import Workflow

my_workflow = Workflow(
    name="my_workflow",
    activities=[fetch, summarize],
)

# Compile to YAML
print(my_workflow.to_yaml())
```

| `Workflow`       | What it is                                                          |
|------------------|---------------------------------------------------------------------|
| `name`           | The definition's name; workflows are started by it                  |
| `activities`     | The workflow's activities                                           |
| `settings`       | Workflow-level settings (see below)                                 |
| `.to_yaml()`     | Compile to a YAML string; `print(workflow)` prints the same         |
| `.to_dict()`     | Convert to a dictionary                                             |

The server gives each deployed definition its version. A definition has no
namespace, and its inputs are not declared in it: see
[Input References](#input-references).

### Workflow Settings

`Workflow` takes workflow-level settings. Nothing is written to the definition
when none is set.

```python
from kruxiaflow import BudgetSettings, SuccessSettings, Workflow, WorkflowSettings

configured = Workflow(
    name="my_workflow",
    activities=[fetch, summarize],
    settings=WorkflowSettings(
        timeout=600,
        max_retries=2,
        budget=BudgetSettings(limit=2.00),
        success=SuccessSettings(all_of=[summarize]),
    ),
)
```

| Setting       | What it does on the server                                                           |
|---------------|--------------------------------------------------------------------------------------|
| `timeout`     | Fails the workflow after this many seconds                                           |
| `max_retries` | Retries for an activity that has no `retry` of its own; `0` is one try and no more   |
| `budget`      | The workflow's cost limit (`limit`, `action`)                                        |
| `success`     | Which activities' completion makes the workflow a success (server 0.15.0 and later)  |

`success` takes `all_of` (every one of these must complete), `any_of` (at least
one of these must complete) or both, each a list of activities or their keys.
With it, the failure of an activity it does not name is not the workflow's
failure; the workflow fails when an activity `all_of` names, or every activity
`any_of` names, has failed or been skipped.

The SDK checks `success` as the server does, when the definition is written:
it names at least one activity, a list that is given is not empty, and every
name is an activity of the workflow.

## Dynamic Workflow Generation

### Parallel Activities with Loops

```python
queries = ["AI workflows", "ML pipelines", "LLM orchestration"]

# Generate parallel search activities
searches = [
    Activity(
        key=f"search_{i}",
        worker="std",
        activity_name="http_request",
        parameters={
            "method": "GET",
            "url": "https://api.search.example.com/search",
            "query": {"q": query},
        },
        outputs=["response"],
    )
    for i, query in enumerate(queries)
]

# Fan-in: aggregate depends on all searches
aggregate = Activity(
    key="aggregate",
    worker="py-std",
    activity_name="script",
    parameters={
        "inputs": {"results": [s["response.body"] for s in searches]},
        "script": "OUTPUT = {'combined': INPUT['results']}",
    },
    depends_on=[s.key for s in searches],
)

parallel_search = Workflow(
    name="parallel_search",
    activities=[*searches, aggregate],
)
```

### Reusable Components

```python
def create_llm_with_fallback(name: str, prompt: str, budget: float) -> list[Activity]:
    """Create activity group with Claude -> GPT-4 fallback."""
    primary = Activity(
        key=f"{name}_claude",
        worker="std",
        activity_name="llm_prompt",
        parameters={"model": "anthropic/claude-haiku-4-5-20251001", "prompt": prompt},
        settings={"budget": {"limit": budget * 0.7}},
    )

    fallback = Activity(
        key=f"{name}_gpt4",
        worker="std",
        activity_name="llm_prompt",
        parameters={"model": "openai/gpt-4o-mini", "prompt": prompt},
        settings={"budget": {"limit": budget * 0.3}},
        depends_on=[Dependency.on(primary, primary.failed)],
    )

    return [primary, fallback]

# Use the reusable component
activities = create_llm_with_fallback(
    "summarize", f"Summarize: {Input('text')}", 1.00
)
summarization = Workflow(
    name="summarization",
    activities=activities,
    # The fallback needs this: either model's summary is a success
    settings=WorkflowSettings(success=SuccessSettings(any_of=activities)),
)
```

## API Client

### Synchronous Client

```python
from kruxiaflow import KruxiaFlow

client = KruxiaFlow(
    api_url="http://localhost:8080",  # or set KRUXIAFLOW_API_URL
    client_id="my-client",  # or set KRUXIAFLOW_CLIENT_ID
    client_secret="your_secret",  # or set KRUXIAFLOW_CLIENT_SECRET
)

# Deploy workflow
result = client.deploy(my_workflow)

# Start workflow instance
instance = client.start_workflow("my_workflow", inputs={"user_id": "123"})

# Check status
status = client.get_workflow(instance["workflow_id"])

# Get output
output = client.get_workflow_output(instance["workflow_id"])

# Cancel (server 0.13.0 and later)
client.cancel_workflow(instance["workflow_id"])
```

`cancel_workflow` ends a workflow that has not ended, with the status
`cancelled`. The server accepts the request and applies it in order with the
workflow's other events, normally within milliseconds, so read the status with
`get_workflow` to see it. Nothing more is scheduled; activities a worker is
already running finish and are recorded.

| The workflow              | `cancel_workflow`                                       |
|---------------------------|---------------------------------------------------------|
| Has not ended             | Returns; the workflow becomes `cancelled`               |
| Is already cancelled      | Returns                                                 |
| Has completed or failed   | Raises `WorkflowAlreadyEndedError`                      |
| Does not exist            | Raises `WorkflowNotFoundError`                          |

A server before 0.13.0 has no cancel operation: it answers 404, which the
client reports as `WorkflowNotFoundError`.

### Async Client

```python
from kruxiaflow import AsyncKruxiaFlow

async with AsyncKruxiaFlow(
    api_url="http://localhost:8080",
    client_id="my-client",
    client_secret="your_secret",
) as client:
    result = await client.deploy(my_workflow)
    status = await client.get_workflow("a-workflow-id")
```

### Authentication

Both clients take the same credentials. Each argument has an environment
variable that is read when the argument is not given.

| Credential           | Arguments                    | Environment variables                              |
|----------------------|------------------------------|----------------------------------------------------|
| Client id and secret | `client_id`, `client_secret` | `KRUXIAFLOW_CLIENT_ID`, `KRUXIAFLOW_CLIENT_SECRET` |
| Token or API key     | `api_token`                  | `KRUXIAFLOW_TOKEN`                                 |

**With a client id and secret the client signs in itself.** It requests a
token on its first request and keeps it. When the server answers 401, it
requests a new token and sends the request once more. A token lasts 24 hours
on the server's defaults, so this is the credential for a client that runs
longer than that. The variables are the ones a worker reads, so code that
makes a client inside a worker's environment needs nothing more.

**A token is sent as it is.** The client cannot renew it: once the server
refuses it, every call raises `AuthenticationError`. An API key (server 0.17.0
and later, `kruxiaflow api-key create`) goes in the same place and does not
expire unless it was created to.

| Given                              | The client                                                         |
|------------------------------------|--------------------------------------------------------------------|
| A client id and secret             | Signs in, and again when its token is refused                      |
| A token                            | Sends it                                                           |
| Both                               | Sends the token first, and signs in when the server refuses it     |
| Only one of the id and the secret  | Raises `ValueError` when it is made                                |
| An id or secret the server refuses | Raises `AuthenticationError` on the first call, with the client id |

## Complete Example

```python
from kruxiaflow import (
    Activity,
    ActivitySettings,
    BudgetSettings,
    CacheSettings,
    Dependency,
    Input,
    KruxiaFlow,
    RetrySettings,
    SecretRef,
    Workflow,
    workflow,
)

# Workflow inputs
document_url = Input("document_url")
notify_email = Input("notify_email")

# Secrets
db_url = SecretRef("db_url")
smtp_url = SecretRef("smtp_url")

# Fetch document
fetch = Activity(
    key="fetch_document",
    worker="std",
    activity_name="http_request",
    parameters={"method": "GET", "url": document_url},
    outputs=["response"],
    settings=ActivitySettings(
        timeout_seconds=30,
        retry=RetrySettings(max_attempts=3),
    ),
)

# Analyze with LLM, only if the document was fetched
analyze = Activity(
    key="analyze",
    worker="std",
    activity_name="llm_prompt",
    parameters={
        "model": "anthropic/claude-haiku-4-5-20251001",
        "prompt": f"Summarize this document:\n\n{fetch['response.body']}",
        "max_tokens": 1000,
    },
    outputs=["result"],
    settings=ActivitySettings(
        budget=BudgetSettings(limit=0.50),
        cache=CacheSettings(ttl=3600),
    ),
    depends_on=[Dependency.on(fetch, fetch["response.status"] == 200)],
)

# Save results
save = Activity(
    key="save_results",
    worker="std",
    activity_name="postgres_query",
    parameters={
        "db_url": db_url,
        "query": "INSERT INTO analyses (doc_url, summary, workflow_id) VALUES ($1, $2, $3)",
        "params": [document_url, analyze["result.content"], workflow.id],
    },
    depends_on=["analyze"],
)

# Send notification
notify = Activity(
    key="notify",
    worker="std",
    activity_name="email_send",
    parameters={
        "smtp_url": smtp_url,
        "from": "analysis@example.com",
        "to": [notify_email],
        "subject": "Analysis complete",
        "text_body": f"Document analyzed. Summary: {analyze['result.content']}",
    },
    depends_on=["save_results"],
)

# Build workflow
wf = Workflow(
    name="document_analysis",
    activities=[fetch, analyze, save, notify],
)

# Deploy
if __name__ == "__main__":
    client = KruxiaFlow(api_url="http://localhost:8080")
    client.deploy(wf)
    print(f"Deployed {wf.name}")
```
