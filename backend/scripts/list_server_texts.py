# textes du serveur qui finissent a l'ecran ou dans un GPX, pour npm run check:terms
# stdlib seulement : tourne avec le python du runner. Une valeur calculee est rendue par {}
import ast
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).parents[1] / "alpineroute"
FILES = ("pipeline.py", *sorted(f"stages/{p.name}" for p in (ROOT / "stages").glob("*.py")), "alpine/imports.py", "gpx_export.py", "evaluate.py", "api/main.py", "api/guard.py", "api/models.py", "dem/grid.py")
TABLES = re.compile(r"(_TEXT|_NAMES|_MONTHS|_LABELS?|_CREDIT)$")


def render(node):
    """Expression -> texte a trous."""
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else "{}"
    if isinstance(node, ast.JoinedStr):
        return "".join(render(v) for v in node.values)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return render(node.left) + render(node.right)
    return "{}"


def branches(node):
    if isinstance(node, ast.IfExp):
        return branches(node.body) + branches(node.orelse)
    return [node]


def collect(path):
    tree, out = ast.parse(path.read_text(encoding="utf-8")), []

    def add(node):
        for n in branches(node):
            text = render(n)
            if re.search(r"[^\W\d_]", text.replace("{}", "")):
                out.append({"text": text, "where": f"{path.relative_to(ROOT).as_posix()}:{n.lineno}"})

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and TABLES.search(t.id) for t in node.targets):
            v = node.value
            for x in v.values if isinstance(v, ast.Dict) else getattr(v, "elts", [v]):
                add(x)
        elif isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and k.value == "message":
                    add(v)
        elif isinstance(node, ast.FunctionDef) and node.name.endswith("_text"):
            for r in ast.walk(node):
                if isinstance(r, ast.Return) and r.value is not None:
                    add(r.value)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in ("_refuse", "Refused") and len(node.args) == 3:
                add(node.args[2])
            elif node.func.id == "ValueError" and path.name in ("models.py", "evaluate.py"):
                add(node.args[0])
            elif node.func.id == "GridTooLargeError":
                add(node.args[0])
    return out


if __name__ == "__main__":
    print(json.dumps([t for f in FILES for t in collect(ROOT / f)]))
