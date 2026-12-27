"""The code in the docs is code the SDK runs.

Two checks, because the docs once described an API that was never written
(chained `.with_*()` methods, #17), and nothing noticed:

- No doc or docstring calls a `.with_*()` method that no SDK class has.
- The Python blocks of the pages that teach workflow definitions run, in
  order, and every workflow they build has the shape the server reads. The
  other pages show fragments of worker code, which are not run.
"""

import ast
import inspect
import linecache
import re
from pathlib import Path

import pytest
import yaml

import kruxiaflow
import kruxiaflow.worker
from kruxiaflow import Activity, Workflow

from .server_shape import assert_server_shape

ROOT = Path(__file__).parent.parent
DOCS = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
SOURCES = sorted((ROOT / "kruxiaflow").rglob("*.py"))

# The pages whose Python blocks are workflow definitions, run block by block
DEFINITION_PAGES = [
    ROOT / "README.md",
    ROOT / "docs" / "quickstart.md",
    ROOT / "docs" / "workflow-definitions.md",
]

# A block with one of these talks to a server: it is compiled, and not run.
# Under an `if __name__ == "__main__":` guard it is not reached, so it may stay
NEEDS_A_SERVER = ("KruxiaFlow(", "WorkerManager(")
MAIN_GUARD = 'if __name__ == "__main__":'

PYTHON_BLOCK = re.compile(r"^```python\n(.*?)^```", re.S | re.M)
WITH_CALL = re.compile(r"\.(with_[a-z_]+)\(")

# A source distribution carries the tests without the docs
pytestmark = pytest.mark.skipif(
    not (ROOT / "docs").is_dir(), reason="the docs directory is not here"
)


def sdk_with_methods() -> set[str]:
    """The `with_*` methods the SDK's own classes have."""
    names: set[str] = set()
    for module in (kruxiaflow, kruxiaflow.worker):
        for _, cls in inspect.getmembers(module, inspect.isclass):
            names.update(name for name in dir(cls) if name.startswith("with_"))
    return names


def python_blocks(path: Path) -> list[tuple[int, str]]:
    """Each Python block of a page, with the line it starts on."""
    text = path.read_text()
    return [
        (text.count("\n", 0, match.start(1)) + 1, match.group(1))
        for match in PYTHON_BLOCK.finditer(text)
    ]


def needs_a_server(source: str) -> bool:
    reached = source.split(MAIN_GUARD)[0]
    return any(marker in reached for marker in NEEDS_A_SERVER)


def compile_block(source: str, where: str):
    # `ScriptActivity.from_function` reads its function's source, so the block
    # has to be findable under the name it was compiled with
    linecache.cache[where] = (len(source), None, source.splitlines(True), where)
    # `await` at the top of a block is how an async example is written
    return compile(source, where, "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)


def test_the_sdk_has_with_methods_to_find():
    # `ActivityResult.with_cost` is one; if none is found the check below is blind
    assert "with_cost" in sdk_with_methods()


@pytest.mark.parametrize(
    "path", DOCS + SOURCES, ids=lambda path: str(path.relative_to(ROOT))
)
def test_no_with_method_that_does_not_exist(path):
    real = sdk_with_methods()
    text = path.read_text()
    missing = sorted(
        {
            f"{name} (line {text.count(chr(10), 0, match.start()) + 1})"
            for match in WITH_CALL.finditer(text)
            if (name := match.group(1)) not in real
        }
    )
    assert not missing, (
        f"{path.relative_to(ROOT)} calls methods no SDK class has: "
        + ", ".join(missing)
    )


@pytest.mark.parametrize(
    "path", DEFINITION_PAGES, ids=lambda path: str(path.relative_to(ROOT))
)
def test_the_definitions_in_a_page_run(path, capsys):
    """The blocks run in order, as one file: later ones use earlier names."""
    namespace: dict = {"__name__": "docs_example"}
    built: dict[int, Workflow] = {}
    activities: dict[int, Activity] = {}
    ran = 0
    for line, source in python_blocks(path):
        where = f"<{path.name}, block at line {line}>"
        code = compile_block(source, where)
        if needs_a_server(source):
            continue
        try:
            exec(code, namespace)
        except Exception as error:
            pytest.fail(
                f"{path.relative_to(ROOT)}, block at line {line}: "
                f"{type(error).__name__}: {error}"
            )
        ran += 1
        for value in namespace.values():
            if isinstance(value, Workflow):
                built[id(value)] = value
            # Most activities on a page are shown on their own, in no workflow
            for item in value if isinstance(value, list) else [value]:
                if isinstance(item, Activity):
                    activities[id(item)] = item
    capsys.readouterr()  # the examples print their YAML

    assert ran, f"{path.name} has no block that was run"
    assert built, f"{path.name} builds no Workflow"
    for workflow in built.values():
        assert_server_shape(yaml.safe_load(workflow.to_yaml()))
    for activity in activities.values():
        on_its_own = Workflow(name="on_its_own", activities=[activity])
        assert_server_shape(yaml.safe_load(on_its_own.to_yaml()))
