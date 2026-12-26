# Changelog

All notable changes to the Kruxia Flow Python SDK are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- **`cancel_workflow` says when a workflow has already ended (#2).** The
  server has had a cancel operation since 0.13.0, so the method works; it
  did not when #2 was written. A workflow that has already completed or
  failed is answered with 409, which the client reported as a plain
  `KruxiaFlowError` with the response body in its text. It now raises
  `WorkflowAlreadyEndedError` (a `KruxiaFlowError`) with the server's
  reason. The docstrings and `docs/workflow-definitions.md` say what
  cancelling does, and that a server before 0.13.0 answers 404.

### Changed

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
