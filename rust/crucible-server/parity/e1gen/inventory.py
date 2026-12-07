"""List test functions that call given names directly. Usage: inventory.py name1,name2 files..."""
import ast, sys
names = set(sys.argv[1].split(","))
for path in sys.argv[2:]:
    tree = ast.parse(open(path).read())
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
            called = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    f = sub.func
                    n = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
                    if n in names:
                        called.add(n)
            if called:
                hits.append(f"{node.name}[{','.join(sorted(called))}]")
    total = sum(1 for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test"))
    if hits:
        print(f"{path} ({len(hits)}/{total}): " + " ".join(hits))
