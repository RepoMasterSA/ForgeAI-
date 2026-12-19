import ast, operator, csv, re
from datetime import date

_ALLOWED = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
            ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg,
            ast.UAdd: operator.pos, ast.Mod: operator.mod}

def safe_calculate(expression):
    tree = ast.parse(expression, mode="eval")
    def visit(node):
        if isinstance(node, ast.Expression): return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int,float)): return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED:
            return _ALLOWED[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED:
            return _ALLOWED[type(node.op)](visit(node.operand))
        raise ValueError("Unsupported calculator expression")
    result = visit(tree)
    if abs(float(result)) > 1e15: raise ValueError("Result exceeds safety limit")
    return result

def csv_lookup(paths, query, limit=5):
    terms = [x.lower() for x in re.findall(r"[A-Za-z0-9_-]+", query)]
    results = []
    for path in paths:
        try:
            with open(path, encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    hay = " ".join(str(v) for v in row.values()).lower()
                    if not terms or all(t in hay for t in terms):
                        results.append({"source": path, "row": row})
                        if len(results) >= limit: return results
        except (OSError, UnicodeError):
            continue
    return results

def current_date():
    return date.today().isoformat()

def weather_lookup(latitude, longitude):
    import requests
    response = requests.get("https://api.open-meteo.com/v1/forecast",
        params={"latitude":latitude,"longitude":longitude,"current":"temperature_2m,wind_speed_10m"},
        timeout=8)
    response.raise_for_status()
    data = response.json().get("current", {})
    return {"temperature_c":data.get("temperature_2m"),
            "wind_speed_kmh":data.get("wind_speed_10m")}

TOOL_REGISTRY = {"calculator": safe_calculate, "csv_lookup": csv_lookup,
                 "current_date": current_date, "weather_lookup": weather_lookup}
