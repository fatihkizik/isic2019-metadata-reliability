"""Verify the extracted distribution with the Python standard library."""
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOK = "ISIC2019_public.ipynb"


def verify(strict=False):
    manifest = ROOT / "MANIFEST.csv"
    with manifest.open(encoding="utf-8", newline="") as stream:
        items = list(csv.DictReader(stream))
    paths = {r["path"] for r in items}
    if len(paths) != len(items) or not {NOTEBOOK, "README.md", "run_public.py", "verify.py"} <= paths:
        raise ValueError("Manifest is incomplete or repeats a path")
    for r in items:
        path = ROOT / r["path"]
        if not path.is_file() or path.is_symlink() or path.resolve() != path or not path.is_relative_to(ROOT):
            raise ValueError(f"Missing or unsafe path {path.name}")
        if path.stat().st_size != int(r["bytes"]) or hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError(f"Integrity failure for {r['path']}")
    if strict:
        content = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if (p.is_file() or p.is_symlink()) and p.relative_to(ROOT).parts[0] != ".git"}
        if content != paths | {"MANIFEST.csv"}:
            raise ValueError("Unexpected files. Use --strict on a clean extraction before running.")
    doc = json.loads((ROOT / NOTEBOOK).read_text(encoding="utf-8"))
    if set(doc) != {"cells", "metadata", "nbformat", "nbformat_minor"} or set(doc["metadata"]) != {"kernelspec", "language_info"}:
        raise ValueError("Unexpected notebook attributes")
    for c in doc["cells"]:
        keys = {"cell_type", "source", "metadata", "id"}
        if c["cell_type"] == "code":
            keys.update({"outputs", "execution_count"})
            if c["outputs"] != [] or c["execution_count"] is not None:
                raise ValueError("Notebook must be unexecuted")
            compile("".join(c["source"]), NOTEBOOK, "exec")
        elif c["cell_type"] != "markdown":
            raise ValueError("Unknown cell type")
        if set(c) != keys or c["metadata"] != {}:
            raise ValueError("Unexpected cell metadata or attachments")
    for r in items:
        if r["path"].endswith(".csv"):
            with (ROOT / r["path"]).open(encoding="utf-8", newline="") as f:
                rows = csv.reader(f, strict=True)
                columns = len(next(rows))
                if any(len(x) != columns for x in rows):
                    raise ValueError("Malformed CSV "+r["path"])
    print(f"PASS. {len(items)} file digests matched. Notebook is source only.")
    return len(items)


if __name__ == "__main__":
    verify(strict="--strict" in sys.argv[1:])
