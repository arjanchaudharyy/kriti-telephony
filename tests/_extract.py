"""Load selected top-level definitions from a script without running it.

Most scripts in this repo run GPU work at import time (NeMo, torch, hard-coded
/home/... paths), so they cannot be imported in CI. This helper parses the
script, keeps only the named top-level functions and assignments, and executes
them in a namespace with the given globals. The tested code is the real code
from the script file, unchanged.
"""
import ast
from pathlib import Path
from typing import Any, Dict, Iterable

REPO = Path(__file__).resolve().parent.parent


def load_defs(rel_path: str, names: Iterable[str], **globals_: Any) -> Dict[str, Any]:
    path = REPO / rel_path
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    wanted = list(names)
    found: Dict[str, ast.stmt] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            found[node.name] = node
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in wanted:
                    found[t.id] = node
    missing = [n for n in wanted if n not in found]
    if missing:
        raise LookupError(f"{rel_path}: no top-level definition for {missing}")
    # Keep source order so assignments run before functions that use them as defaults.
    body = [n for n in tree.body if any(n is v for v in found.values())]
    module = ast.Module(body=body, type_ignores=[])
    ns: Dict[str, Any] = {"__name__": "extracted", **globals_}
    exec(compile(module, str(path), "exec"), ns)
    return ns
