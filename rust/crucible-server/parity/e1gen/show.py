"""Print the source of the named test functions. Usage: show.py file name1,name2 (empty: all tests)"""
import ast, sys
path = sys.argv[1]
want = set(sys.argv[2].split(",")) if len(sys.argv) > 2 and sys.argv[2] else None
src = open(path).read()
tree = ast.parse(src)
for node in ast.walk(tree):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (want is None and node.name.startswith("test") or want and node.name in want):
        start = node.decorator_list[0].lineno if node.decorator_list else node.lineno
        print(f"# {path}:{start}")
        print("\n".join(src.splitlines()[start-1:node.end_lineno]))
