# Python SDK Quick Start

Get started with the Kruxia Flow Python SDK in minutes.

## Installation

```bash
pip install kruxiaflow        # or: uv add kruxiaflow
```

For worker development, no additional installation is required - the worker SDK is included.

## Architecture Overview

The Python SDK has two distinct contexts:

```
┌─────────────────────────────────────────────────────────────────┐
│  WORKFLOW DEFINITION (my_workflow.py)                           │
│  ─────────────────────────────────────                          │
│  Describes WHAT to run. Compiles to YAML and deploys to API.    │
│                                                                 │
│  from kruxiaflow import Activity, Workflow                      │
│  activity = Activity(                                           │
│      key="process",                                             │
│      worker="my-worker",       ← references the worker          │
│      activity_name="analyze",  ← and one of its activities      │
│  )                                                              │
└─────────────────────────────────────────────────────────────────┘
                              │
                              │ deploys to
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                     KRUXIA FLOW API SERVER                      │
└─────────────────────────────────────────────────────────────────┘
                              ▲
                              │ polls for work
                              │
┌─────────────────────────────────────────────────────────────────┐
│  WORKER PROCESS (my_worker.py)                                  │
│  ─────────────────────────────                                  │
│  Contains the actual CODE that executes activities.             │
│                                                                 │
│  from kruxiaflow.worker import activity, ActivityResult         │
│  @activity()                                                    │
│  async def analyze(params, ctx):  ← actual implementation       │
│      return ActivityResult.value("result", ...)                 │
└─────────────────────────────────────────────────────────────────┘
```

**Key distinction:**
- **`kruxiaflow.Activity`** - Workflow definition (describes what to run)
- **`kruxiaflow.worker.Activity`** - Worker implementation (the code that runs)

## Your First Workflow

Workflow definitions describe the structure and flow of activities.

**File: `my_workflow.py`** (Workflow Definition)

```python
from kruxiaflow import Activity, Input, Workflow

# A workflow input: its value is given when the workflow is started
webhook_url = Input("webhook_url")

# Step 1: Fetch data from an API
fetch_data = Activity(
    key="fetch_data",
    worker="std",
    activity_name="http_request",
    parameters={
        "method": "GET",
        "url": "https://api.example.com/data",
    },
    outputs=["response"],
)

# Step 2: Send a notification with the fetched data
# fetch_data["response.body"] refers to the first step's output
send_notification = Activity(
    key="send_notification",
    worker="std",
    activity_name="http_request",
    parameters={
        "method": "POST",
        "url": webhook_url,
        "headers": {"Content-Type": "application/json"},
        "body": {"data": fetch_data["response.body"]},
    },
    depends_on=["fetch_data"],
)

# Build the workflow
workflow = Workflow(
    name="my_first_workflow",
    activities=[fetch_data, send_notification],
)

# Print the compiled YAML
print(workflow.to_yaml())
```

Run it:

```bash
python my_workflow.py
```

This prints the compiled YAML workflow definition.

## Deploy to Kruxia Flow

**File: `my_workflow.py`** (Workflow Definition)

```python
from kruxiaflow import KruxiaFlow

# Deploy to a running Kruxia Flow server. The client signs in with
# KRUXIAFLOW_CLIENT_ID and KRUXIAFLOW_CLIENT_SECRET (or pass client_id=...
# and client_secret=...)
client = KruxiaFlow(api_url="http://localhost:8080")

# Deploy the workflow definition
result = client.deploy(workflow)
print(f"Deployed: {result['name']} v{result['version']}")

# Start a workflow instance
instance = client.start_workflow(
    "my_first_workflow",
    inputs={"webhook_url": "https://example.com/webhook"},
)
print(f"Started workflow: {instance['workflow_id']}")
```

Set the two variables before running it. The server's quick start says
[where an install's client id and secret are](https://github.com/kruxia/kruxiaflow/blob/main/docs/quickstart.md#credentials):

```bash
export KRUXIAFLOW_CLIENT_ID=kruxiaflow-local
export KRUXIAFLOW_CLIENT_SECRET=your_secret
python my_workflow.py
```

The client requests a token on its first request, and a new one when the
server refuses the one it has. [Authentication](workflow-definitions.md#authentication)
has the other ways to give a client its credentials.

## Key Concepts

### Activities (Workflow Definition)

In workflow definitions, activities describe WHAT to run:

**File: `my_workflow.py`** (Workflow Definition)

```python
from kruxiaflow import Activity, ActivitySettings, RetrySettings

activity = Activity(
    key="unique_key",
    worker="std",  # the worker that runs it
    activity_name="http_request",  # which of the worker's activities
    parameters={"method": "GET", "url": "https://api.example.com"},
    settings=ActivitySettings(
        timeout_seconds=60,
        retry=RetrySettings(max_attempts=3),
    ),
)
```

### Dependencies (Workflow Definition)

Control execution order with dependencies:

**File: `my_workflow.py`** (Workflow Definition)

```python
step1 = Activity(key="step1", worker="std", activity_name="echo")

step2 = Activity(
    key="step2",
    worker="std",
    activity_name="echo",
    depends_on=["step1"],  # Waits for step1 to complete
)
```

### Output References (Workflow Definition)

Reference outputs from previous activities:

**File: `my_workflow.py`** (Workflow Definition)

```python
from kruxiaflow import SecretRef

# Access nested JSON paths
save = Activity(
    key="save",
    worker="std",
    activity_name="postgres_query",
    parameters={
        "db_url": SecretRef("db_url"),
        "query": "INSERT INTO results (value) VALUES ($1)",
        "params": [fetch_data["response.body.data.value"]],
    },
    depends_on=["fetch_data"],
)
```

### Expressions (Workflow Definition)

Use expressions for values that are known only when the workflow runs:

**File: `my_workflow.py`** (Workflow Definition)

```python
from kruxiaflow import Input, SecretRef

# A workflow input, given when the workflow is started
user_id = Input("user_id")

# A secret, loaded from the Kruxia Flow secrets store
api_key = SecretRef("OPENAI_API_KEY")

lookup = Activity(
    key="lookup",
    worker="std",
    activity_name="http_request",
    parameters={
        "method": "GET",
        "url": f"https://api.example.com/users/{user_id}",
        "headers": {"Authorization": f"Bearer {api_key}"},
    },
)
```

## Next Steps

- [Workflow Definitions Guide](workflow-definitions.md) - Complete API reference for workflow definitions
- [Custom Workers Guide](custom-workers.md) - Build your own Python activity implementations
- [Standard Workers Guide](standard-workers.md) - Use pre-built Python workers
