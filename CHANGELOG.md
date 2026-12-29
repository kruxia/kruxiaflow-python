# Changelog

All notable changes to the Kruxia Flow Python SDK are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **The clients sign in with a client id and secret (#27).** `KruxiaFlow` and
  `AsyncKruxiaFlow` take `client_id` and `client_secret`, or read
  `KRUXIAFLOW_CLIENT_ID` and `KRUXIAFLOW_CLIENT_SECRET`, the variables a worker
  reads. The client requests a token on its first request, and on a 401
  requests a new one and sends the request once more, so it can run for longer
  than a token lasts (24 hours on the server's defaults). Before, the clients
  took only a token, which a user had to request by other means and which the
  client could not renew.
  - A token (`api_token`, `KRUXIAFLOW_TOKEN`) still works and is sent as it is.
  - Given both, the client sends the token first and signs in when the server
    refuses it.
  - Only one of the id and the secret raises `ValueError` when the client is
    made.
  - An id or secret the server refuses raises an `AuthenticationError` that
    says so and names the client id.
  - The sign-in is sent on a connection of its own. The server may close the
    connection it answered 401 on without saying so, and a sign-in sent on
    that connection got no answer.
- **A `Workflow` takes settings (#10).** `Workflow(settings=WorkflowSettings(...))`
  writes the server's workflow-level `settings`: `timeout`, `max_retries`,
  `budget` and `success` (`SuccessSettings`, with `all_of` and `any_of`, each a
  list of activities or keys). Nothing is written when none is set. `success`
  is checked as the server checks it: it names at least one activity, a list
  that is given is not empty, and every name is an activity of the workflow.
- **`Activity.failed` is documented as a fallback.** Since server 0.15.0 a
  workflow fails when its success can no longer be reached, and a dependency
  on a failure is refused at deployment unless `settings.success` makes the
  workflow able to carry on. Before this release the SDK had no way to write
  that setting, so every workflow that used `Activity.failed` was refused by
  such a server. The docstring, the README and
  `docs/workflow-definitions.md` now show the two together, and say that
  nothing runs because a workflow failed.

### Fixed

- **A worker signs in again on a connection of its own (#31).** When its
  token was refused, the worker's client signed in again on the connection
  the refusal came on. The server may close that connection without saying
  so (it does, up to 0.17.0, when it refuses a request before the request's
  body has arrived), and the sign-in then got no answer: `Server disconnected
  without sending a response`. It is a race, at the moment a token expires
  (24 hours on the server's defaults). A poll or a heartbeat it happened to
  was tried again later. A completion it happened to was reported as a
  failure to be retried, so an activity that had finished ran again. The
  sign-in is now sent on its own connection, as the clients' is (#30).
- **`iteration_scoped`, `streaming` and `cache` are written where the server
  reads them (#6).** The first two were written under an activity's
  `settings`, and `cache` as a map (`enabled`, `ttl`, `key`); a server from
  0.14.0 refuses all three at deployment, and earlier ones dropped the first
  two in silence.
  - `iteration_scoped` and `streaming` are written on the activity, beside
    `settings`. `Activity` takes them as fields of its own;
    `ActivitySettings` still accepts them, and giving both with different
    values is an error.
  - `cache` is written as `cache: true` (or `false`) with `cache_ttl` in
    seconds. `ActivitySettings(cache=True)` is accepted, and `CacheSettings`'
    `ttl` is optional (the server has a default).
  - **`CacheSettings(key=...)` is refused.** The server works the cache key
    out from the activity's name and parameters, so a key given here was
    never used.
- **`base_seconds` and `max_seconds` of a retry are whole seconds (#7, by
  @barkya28 in #9).** They were written as floats (`2.0`), which the server
  refuses; examples 04 and 05 could not be deployed. A value with a fraction
  is refused by the SDK.
- **The tests check definitions against the server's shape**
  (`tests/server_shape.py`, from the server at 0.16.1), for the keys and
  value types above and for every example in `examples/`.
- **`Activity.succeeded` compares with `completed` (#11).** It wrote
  `{{ key.status == 'succeeded' }}`, a status the server doesn't have, so the
  condition was false for every activity: a step that depended on it was
  skipped, and the workflow still ended `completed`. The server's statuses are
  now listed in one place, `ActivityStatus`, which `failed` and `succeeded`
  use. `Activity.status_is(status)` writes the condition for any of them and
  refuses a name the server doesn't have.
- **`cancel_workflow` says when a workflow has already ended (#2).** The
  server has had a cancel operation since 0.13.0, so the method works; it
  did not when #2 was written. A workflow that has already completed or
  failed is answered with 409, which the client reported as a plain
  `KruxiaFlowError` with the response body in its text. It now raises
  `WorkflowAlreadyEndedError` (a `KruxiaFlowError`) with the server's
  reason. The docstrings and `docs/workflow-definitions.md` say what
  cancelling does, and that a server before 0.13.0 answers 404.
- **Conditions are written in the server's syntax (#18).** `&`, `|`, `~`,
  `and_()`, `or_()`, `not_()` and `contains()` wrote `&&`, `||`, `!` and
  `contains`, which the server's templates don't have: a condition that used
  one deployed, and then failed the workflow with a template error. They now
  write `and`, `or`, `not` and `in`.
  - A comparison with `None` writes `none`. It wrote `null`, which the server
    reads as a name that isn't defined, so `x == None` was false for a value
    that is `null`.
  - `is_null(x)` is true when `x` is `null` or is not there, and
    `is_not_null(x)` is its opposite. Before, `is_null` was true only for a
    value that was not there, and `is_not_null` was true for `null`.
- **The docs use the API the SDK has (#17).** The quick start, the workflow
  definitions guide, the README and the docstrings built workflows with
  chained `.with_*()` methods that were never written; the quick start's first
  example failed on its first statement. They are rewritten to the
  constructor form (`Activity(key=..., worker=..., activity_name=...,
  parameters=..., depends_on=[...])`), with activities, parameters and output
  paths the standard worker has. They also say `KRUXIAFLOW_TOKEN`, the
  variable the client reads (the docs' half of #3), and no longer set a
  version, a namespace or inputs on a `Workflow`.
- **The docs' code is run by the tests** (`tests/test_docs.py`): the Python
  blocks of the README, the quick start and the definitions guide run in
  order, every workflow and activity they build is checked against the
  server's shape, and no doc or docstring may call a `.with_*()` method that
  no SDK class has.
- **`Input(..., default=...)` has an effect (#20).** The default is written
  into the reference, `{{(INPUT.count | default(10))}}`, and the server
  applies it when the workflow is started without that input. It was not sent
  at all. `type` and `required` remain descriptions in your code; the server
  does not check them.
- A `None`, `True` or `False` inside a list in a condition (`in_(x, [None])`)
  is written as the server's `none`, `true` or `false`.
- **`deploy()` and `start_workflow()` call the server's routes (#16).** They
  called routes the server never had, so neither worked: `deploy` posted the
  definition to the route that starts a workflow (422), and `start_workflow`
  posted to `/api/v1/workflows/start` (405).
  - `deploy` sends the definition as YAML to `/api/v1/workflow_definitions`
    and returns the server's `name`, `version` and `created_at`. A refused
    definition raises `DeploymentError` with the server's reasons in words.
  - `start_workflow` sends `definition_name` and `input` to
    `/api/v1/workflows` and returns `workflow_id`, `definition_name`,
    `definition_version`, `status` and `created_at`. Its arguments are
    unchanged, and it takes a new `unique_key`: a second start with the same
    key raises `DuplicateWorkflowError`.
  - `AsyncKruxiaFlow` has `start_workflow`, `get_workflow_output` and
    `get_activity_output` (by @deangoodmanson in #1), with the same routes.
- **Live tests** (`tests/live`, a `live` job in CI): the SDK against a real
  Kruxia Flow server, pinned to 0.16.1. They cover the client's calls, the
  settings and conditions the SDK writes, and deploying every example.
- **The API clients work with a `kruxiaflow serve --insecure-dev` server** (#3).
  A token is now optional: with no `api_token` and no `KRUXIAFLOW_TOKEN`, the
  clients send no `Authorization` header instead of raising `ValueError`. If a
  server then answers 401, the `AuthenticationError` says no token was set. A
  `"${VAR}"` token whose variable is unset still raises `ValueError`.
  The live tests run a second server in that mode (`KRUXIAFLOW_LIVE_DEV_URL`).

### Changed

- **Arguments a model does not know are refused (#20).** `Activity`,
  `Workflow`, `Dependency` and the settings models raise a `ValidationError`
  for an unknown argument. A misspelled one (`paramters=`,
  `RetrySettings(attempts=3)`) was dropped without a word, and the definition
  was deployed without it. **This breaks code that passes such an argument**:
  remove it, or correct its name. An output's type may be given under the
  server's key: `{"name": "report", "type": "file"}`.
- **`workflow.<name>` is an `AttributeError` unless the server provides it
  (#20).** It provides `workflow.id` and `workflow.status`. Any other name,
  such as `workflow.name`, was written as a reference that reads as nothing.
- **`EnvRef` is deprecated (#20).** It writes `${NAME}`, which the server does
  not replace, so the activity receives that text. Constructing one warns
  (`DeprecationWarning`) and names what to use: `SecretRef`, `Input`, or
  `os.environ`.
- Package version is now derived from the git tag via `hatch-vcs`;
  `pyproject.toml` no longer contains a version field, making tag–package
  drift (as in 0.4.1) structurally impossible. Cutting a release is now just
  publishing a GitHub Release — no version-bump commit required.

## [0.4.1] - 2026-07-17

Docker-only release: first successful automated `kruxia/kruxiaflow-py-std`
image publish (`0.4.1`, `0.4`, `latest`) after Docker Hub credentials were
configured. Package contents are identical to 0.4.0 — `pyproject.toml` was not
bumped, so no new PyPI upload occurred (PyPI remains at 0.4.0).

## [0.4.0] - 2026-07-17

First PyPI release.

### Changed

- **Distribution renamed** from `kruxiaflow-python` (GitHub-install only) to
  `kruxiaflow` on PyPI. The import package is unchanged (`import kruxiaflow`);
  existing code needs no modification.
- **License changed from MIT to Apache-2.0**, unifying with the Kruxia Flow
  engine license. Versions prior to 0.4.0 remain MIT. Added a `NOTICE` file.

### Added

- Release automation: the `kruxia/kruxiaflow-py-std` worker image is now built and
  pushed automatically on each release, version-tagged to match the SDK
  (amd64; arm64 deferred).
- `CHANGELOG.md` (this file).

## [0.3.0] - 2026

Final GitHub-install release under the MIT license (`kruxiaflow-python`).
Workflow definition DSL, `ScriptActivity`, and the worker SDK
(poll/heartbeat/complete loop with `@activity` registration).
