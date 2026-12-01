"""Execute a notebook in place and refresh its outputs, without Jupyter.

usage: python3 run_notebook.py NAME.ipynb
Cells run top to bottom in one namespace; stdout of each cell becomes its
output. Stops at the first failing cell and leaves the file untouched."""
import json, io, sys, contextlib, traceback
path = sys.argv[1]
nb = json.load(open(path))
ns = {"__name__": "__main__"}
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            exec(compile(src, "%s cell %d" % (path, i), "exec"), ns)
        except Exception:
            traceback.print_exc(file=buf)
            print(buf.getvalue(), file=sys.__stdout__)
            sys.exit("%s: cell %d failed" % (path, i))
    out = buf.getvalue()
    c["execution_count"] = i + 1
    c["outputs"] = [{"output_type": "stream", "name": "stdout", "text": out.splitlines(keepends=True)}] if out else []
json.dump(nb, open(path, "w"), indent=1, ensure_ascii=False)
print("ran", path)
