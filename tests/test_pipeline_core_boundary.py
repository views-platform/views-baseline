"""Only the manager imports views-pipeline-core (ADR-002, ADR-013; risk register C-09; #205).

`views_baseline/manager/baseline_manager.py` is the one adapter to the pipeline. Every other
module, the models included, must work without views-pipeline-core, so that the model tests
run without it and a pipeline-core change can only break the manager.

The check reads source, it does not import it. It fails on any import of
``views_pipeline_core`` outside the manager:
- at module level or inside a function;
- under ``if TYPE_CHECKING:`` too (the rule is "does not import", not "not at runtime");
- or as a module name in a string, which is how ``importlib.import_module`` would do it.
"""

import ast
import pathlib

PKG = pathlib.Path(__file__).resolve().parent.parent / "views_baseline"
MANAGER = PKG / "manager" / "baseline_manager.py"
FORBIDDEN = "views_pipeline_core"


def _pipeline_core_imports(path: pathlib.Path) -> list[int]:
    """Line numbers in ``path`` that import views-pipeline-core, by statement or by name."""
    lines = []
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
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


def test_only_the_manager_imports_views_pipeline_core():
    modules = sorted(PKG.rglob("*.py"))
    assert len(modules) > 20, f"found only {len(modules)} modules under {PKG}"
    offenders = {
        p.relative_to(PKG).as_posix(): lines
        for p in modules
        if p != MANAGER and (lines := _pipeline_core_imports(p))
    }
    assert offenders == {}, (
        "Only manager/baseline_manager.py may import views_pipeline_core (ADR-002, ADR-013). "
        f"Found it in (module: line numbers): {offenders}"
    )


def test_the_manager_is_where_the_check_says():
    """If the manager moves or stops importing pipeline-core, the allowed path above is stale."""
    assert _pipeline_core_imports(MANAGER), f"{MANAGER} no longer imports {FORBIDDEN}"


def test_the_check_sees_every_form_of_import(tmp_path):
    src = tmp_path / "m.py"
    forms = [
        "import views_pipeline_core",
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
