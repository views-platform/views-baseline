"""Only the manager imports views-pipeline-core (ADR-002, ADR-013; risk register C-09; #205).

`views_baseline/manager/baseline_manager.py` is the one adapter to the pipeline. Every other
module, the models included, must work without views-pipeline-core, so that the model tests
run without it and a pipeline-core change can only break the manager.

Two checks, because each misses what the other sees:
- **Source scan.** Reads every ``.py`` file under ``views_baseline/`` and fails on any import
  of ``views_pipeline_core`` outside the manager: at module level, inside a function (which
  an import never runs), under ``if TYPE_CHECKING:``, or as a module name in a string (how
  ``importlib.import_module`` would do it). It names the file and line.
- **Import with pipeline-core blocked.** In a fresh interpreter where ``views_pipeline_core``
  cannot be imported, imports every module except the manager. This catches what the scan
  cannot spell out: a module that imports the manager, a symlinked directory, a module name
  built at runtime at module level.

Not caught by either: a module name built at runtime inside a function body, or ``exec``.
"""

import ast
import pathlib
import subprocess
import sys
import textwrap

PKG = pathlib.Path(__file__).resolve().parent.parent / "views_baseline"
MANAGER = PKG / "manager" / "baseline_manager.py"
FORBIDDEN = "views_pipeline_core"


def _pipeline_core_imports(path: pathlib.Path) -> list[int]:
    """Line numbers in ``path`` that import views-pipeline-core, by statement or by name."""
    # Bytes, so that a file's own declared encoding (PEP 263) is honoured.
    tree = ast.parse(path.read_bytes(), filename=str(path))
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""] if node.level == 0 else []
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            names = [node.value]
        else:
            continue
        if any(n == FORBIDDEN or n.startswith(FORBIDDEN + ".") for n in names):
            lines.append(node.lineno)
    return lines


def _offenders(pkg: pathlib.Path, allowed: pathlib.Path) -> dict[str, list[int]]:
    """{module path: line numbers} for every ``.py`` under ``pkg`` but ``allowed`` that
    imports views-pipeline-core."""
    return {
        p.relative_to(pkg).as_posix(): lines
        for p in sorted(pkg.rglob("*.py"))
        if p != allowed and (lines := _pipeline_core_imports(p))
    }


def test_only_the_manager_imports_views_pipeline_core():
    # A wrong PKG path would scan nothing and pass; there are about 50 modules.
    assert len(list(PKG.rglob("*.py"))) > 20, f"found almost no modules under {PKG}"
    offenders = _offenders(PKG, MANAGER)
    assert offenders == {}, (
        "Only manager/baseline_manager.py may import views_pipeline_core (ADR-002, ADR-013). "
        f"Found it in (module: line numbers): {offenders}"
    )


def test_every_other_module_imports_with_pipeline_core_blocked():
    script = textwrap.dedent(f"""
        import pkgutil, sys
        sys.modules[{FORBIDDEN!r}] = None    # any import of it now raises ImportError
        import views_baseline
        assert views_baseline.__file__.startswith({str(PKG)!r}), views_baseline.__file__
        seen = []
        for m in pkgutil.walk_packages(views_baseline.__path__, "views_baseline.",
                                       onerror=lambda name: sys.exit("cannot import " + name)):
            if m.name != "views_baseline.manager.baseline_manager":
                __import__(m.name)
                seen.append(m.name)
        print(len(seen))
    """)
    run = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         cwd=PKG.parent)
    assert run.returncode == 0, (
        "A module other than manager/baseline_manager.py needs views_pipeline_core to import "
        f"(ADR-002, ADR-013):\n{run.stderr[-3000:]}"
    )
    assert int(run.stdout.split()[-1]) > 20, f"imported almost no modules: {run.stdout}"


def test_the_manager_is_where_the_check_says():
    """If the manager moves or stops importing pipeline-core, the allowed path above is stale."""
    assert _pipeline_core_imports(MANAGER), f"{MANAGER} no longer imports {FORBIDDEN}"


def test_the_check_sees_every_form_of_import(tmp_path):
    src = tmp_path / "m.py"
    forms = [
        "import views_pipeline_core",
        "import os, views_pipeline_core",
        "import views_pipeline_core.managers.model as m",
        "from views_pipeline_core.files.utils import read_dataframe",
        "def f():\n    from views_pipeline_core import x",
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import views_pipeline_core",
        "import importlib\nimportlib.import_module('views_pipeline_core.managers')",
    ]
    for form in forms:
        src.write_text(form + "\n")
        assert _pipeline_core_imports(src), f"missed: {form!r}"
    for allowed in ["import views_pipeline_core_extra", "x = 'see views_pipeline_core docs'",
                    "from .views_pipeline_core import y"]:
        src.write_text(allowed + "\n")
        assert not _pipeline_core_imports(src), f"false alarm: {allowed!r}"


def test_only_the_manager_file_itself_is_exempt(tmp_path):
    """The exemption is one file: not its folder, not other files of that name, not skipping
    ``__init__.py``."""
    imp = "import views_pipeline_core\n"
    for rel in ["manager/baseline_manager.py", "manager/other.py", "manager/__init__.py",
                "__init__.py", "model/baseline_manager.py"]:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(imp)
    found = _offenders(tmp_path, tmp_path / "manager" / "baseline_manager.py")
    assert sorted(found) == ["__init__.py", "manager/__init__.py", "manager/other.py",
                             "model/baseline_manager.py"]
