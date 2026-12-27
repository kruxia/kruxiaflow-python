"""Every example is a definition the server reads as it is written."""

import importlib.util
from pathlib import Path

import pytest
import yaml

from kruxiaflow.models import Workflow

from .server_shape import assert_server_shape

EXAMPLES = Path(__file__).parent.parent / "examples"
PYTHON_EXAMPLES = sorted(EXAMPLES.glob("[0-9]*.py"))
YAML_EXAMPLES = sorted(EXAMPLES.glob("*.yaml"))

# A source distribution carries the tests without the examples
pytestmark = pytest.mark.skipif(
    not EXAMPLES.is_dir(), reason="the examples directory is not here"
)


def workflows_of(path: Path) -> list[Workflow]:
    """The workflows an example module builds."""
    spec = importlib.util.spec_from_file_location(f"example_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return [value for value in vars(module).values() if isinstance(value, Workflow)]


def test_there_are_examples():
    assert PYTHON_EXAMPLES
    assert YAML_EXAMPLES


@pytest.mark.parametrize("path", PYTHON_EXAMPLES, ids=lambda path: path.name)
def test_python_example_has_the_servers_shape(path):
    workflows = workflows_of(path)
    assert workflows, f"{path.name} builds no Workflow"
    for workflow in workflows:
        assert_server_shape(yaml.safe_load(workflow.to_yaml()))


@pytest.mark.parametrize("path", YAML_EXAMPLES, ids=lambda path: path.name)
def test_yaml_example_has_the_servers_shape(path):
    assert_server_shape(yaml.safe_load(path.read_text()))
