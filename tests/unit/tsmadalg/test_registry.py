from importlib.metadata import metadata, requires
from pathlib import Path
from pkgutil import iter_modules

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from tsmadalg import algorithms
from tsmadalg.tools import registry
from tsmadalg.tools.registry import get_algorithm_class, list_algorithms

NON_ALGORITHM_EXTRAS = {"algorithms", "tools", "dev"}
REINSTALL_HINT = "update src/tsmadalg/pyproject.toml, then reinstall tsmadalg to refresh its metadata"


def _builtin_algorithm_extras() -> set[str]:
    """Return the normalized extra names expected for the algorithms under tsmadalg/algorithms/."""
    algorithms_dir = Path(algorithms.__file__).parent
    return {canonicalize_name(m.name) for m in iter_modules([str(algorithms_dir)]) if m.ispkg}


def test_registry_lists_filters_and_resolves_fake_algorithms(fake_algorithms):
    """Check that registry helpers list, filter, resolve, and reject algorithms correctly."""
    registry = list_algorithms()
    assert registry["fake_algorithm"]["status"] == "available"
    assert registry["fake_algorithm"]["version"] == "1.2.3"
    assert registry["unavailable_algorithm"]["status"] == "unavailable"
    assert registry["unavailable_algorithm"]["error_message"] == "missing optional dependency"

    available = list_algorithms(include_unavailable=False)
    assert "fake_algorithm" in available
    assert "unavailable_algorithm" not in available

    algorithm_class = get_algorithm_class("fake_algorithm")
    assert algorithm_class.__name__ == "FakeAlgorithm"

    with pytest.raises(ValueError, match="Unknown algorithm"):
        get_algorithm_class("missing_algorithm")

    with pytest.raises(ValueError, match="missing optional dependency"):
        get_algorithm_class("unavailable_algorithm")


def test_registry_requires_exactly_one_algorithm_class(fake_algorithms):
    """Check that an algorithm whose main.py defines no AnomalyDetection subclass is unavailable."""
    (fake_algorithms / "no_class_algorithm").mkdir()
    (fake_algorithms / "no_class_algorithm" / "__init__.py").write_text("")
    (fake_algorithms / "no_class_algorithm" / "main.py").write_text("from tsmadkit import AnomalyDetection\n")

    meta = list_algorithms()["no_class_algorithm"]
    assert meta["status"] == "unavailable"
    assert meta["error_type"] == "LookupError"


def test_registry_suggests_extra_for_missing_module(fake_algorithms, monkeypatch):
    """Check that a missing module points to the algorithm's extra, when tsmadalg declares one."""
    (fake_algorithms / "missing_module_algorithm").mkdir()
    (fake_algorithms / "missing_module_algorithm" / "__init__.py").write_text("")
    (fake_algorithms / "missing_module_algorithm" / "main.py").write_text("import tsmadalg_missing_module\n")

    meta = list_algorithms()["missing_module_algorithm"]
    assert meta["error_type"] == "ModuleNotFoundError"
    assert "pip install" not in meta["error_message"]

    monkeypatch.setattr(registry, "_get_extras", lambda: {"missing-module-algorithm"})
    meta = list_algorithms()["missing_module_algorithm"]
    assert meta["error_message"].startswith("No module named 'tsmadalg_missing_module'")
    assert meta["error_message"].endswith('pip install "tsmadalg[missing_module_algorithm]"')


def test_each_builtin_algorithm_declares_an_extra():
    """Check that the extras of tsmadalg match the algorithms under tsmadalg/algorithms/."""
    extras = {canonicalize_name(e) for e in metadata("tsmadalg").get_all("Provides-Extra")}
    assert extras - NON_ALGORITHM_EXTRAS == _builtin_algorithm_extras(), REINSTALL_HINT


def test_algorithms_extra_includes_every_algorithm_extra():
    """Check that the "algorithms" extra installs the extra of every algorithm under tsmadalg/algorithms/."""
    included = set()
    for line in requires("tsmadalg"):
        requirement = Requirement(line)
        if requirement.name == "tsmadalg" and requirement.marker and requirement.marker.evaluate({"extra": "algorithms"}):
            included |= {canonicalize_name(e) for e in requirement.extras}
    assert included == _builtin_algorithm_extras(), REINSTALL_HINT
