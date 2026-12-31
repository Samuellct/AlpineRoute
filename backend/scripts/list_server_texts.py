# textes du serveur qui finissent a l'ecran ou dans un GPX, pour npm run check:terms
# stdlib seulement : tourne avec le python du runner. Une valeur calculee est rendue par {}
# --codes : les codes que le client traduit lui-meme (erreurs, etapes, couches, motifs)
import ast
import json
import pathlib
import re
import sys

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


def _strings(node):
    return [n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)]


def _name(node):
    return getattr(node, "id", getattr(node, "attr", ""))


def codes():
    """{famille: {code: ou}} : tout ce qui part au client sous forme de code."""
    out = {"errors": {}, "steps": {}, "layers": {}, "reasons": {}}

    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()

        def add(kind, node, values):
            for v in values:
                out[kind].setdefault(v, f"{rel}:{node.lineno}")

        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Assign):
                names = {_name(t) for t in node.targets}
                if names & {"code"}:                                    # classes d'erreur
                    add("errors", node, _strings(node.value) if isinstance(node.value, ast.Constant) else [])
                for name, kind in (("_ERROR_TEXT", "errors"), ("_STEP_WEIGHTS", "steps"), ("PROFILE_REASON_TEXT", "reasons"), ("_LAYER_LABELS", "layers")):
                    if name in names:
                        add(kind, node, [k.value for k in node.value.keys])
                if "_HTTP_CODE" in names:
                    add("errors", node, [v.elts[0].value for v in node.value.values])
                if names & {"layers", "layers_used"} and isinstance(node.value, ast.List):
                    add("layers", node, _strings(node.value))
            elif isinstance(node, ast.Dict):
                keys = {k.value: v for k, v in zip(node.keys, node.values) if isinstance(k, ast.Constant)}
                if "detail" in keys and isinstance(keys.get("code"), ast.Constant):
                    add("errors", node, [keys["code"].value])
                if isinstance(keys.get("step"), ast.Constant):
                    add("steps", node, [keys["step"].value])
                if isinstance(keys.get("layers_used"), ast.List):
                    add("layers", node, _strings(keys["layers_used"]))
            elif isinstance(node, ast.Call):
                name = _name(node.func)
                if name in ("_refuse", "Refused") and len(node.args) == 3:
                    add("errors", node, _strings(node.args[1]))
                elif name == "append" and _name(node.func.value) in ("layers", "layers_used"):
                    add("layers", node, _strings(node.args[0]))
                elif name == "_network_done" and len(node.args) == 4:
                    add("layers", node, _strings(node.args[3]))
                for k in node.keywords:
                    if k.arg == "code" and isinstance(k.value, ast.Constant):
                        add("errors", node, [k.value.value])
                    if k.arg == "step" and isinstance(k.value, ast.Constant):
                        add("steps", node, [k.value.value])
    return out


if __name__ == "__main__":
    if "--codes" in sys.argv:
        print(json.dumps(codes()))
        sys.exit()
    print(json.dumps([t for f in FILES for t in collect(ROOT / f)]))
