"""Execute only the aggregate notebook in an isolated local kernel."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import zipfile

from verify import ROOT, NOTEBOOK, verify


def run():
    verify()
    import nbformat
    from nbclient import NotebookClient
    from jupyter_client import AsyncKernelManager

    doc = nbformat.read(ROOT / NOTEBOOK, as_version=4)
    nbformat.validate(doc)
    start = time.monotonic()
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", MPLBACKEND="Agg")
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        kernels = t / "kernels" / "aggregate"
        kernels.mkdir(parents=True)
        spec = {"argv":[sys.executable, "-B", "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                "display_name":"Aggregate reporting", "language":"python"}
        (kernels / "kernel.json").write_text(json.dumps(spec), encoding="utf-8")
        os.environ.update(JUPYTER_PATH=tmp, IPYTHONDIR=str(t/"ipy"), MPLCONFIGDIR=str(t/"mpl"),
                          JUPYTER_CONFIG_DIR=str(t/"jupyter"))

        class LocalKernel(AsyncKernelManager):
            def __init__(self, *args, **kwargs):
                if os.name == "posix" and len(tmp) < 75:
                    kwargs.update(transport="ipc", ip=str(t/"rc"))
                super().__init__(*args, **kwargs)

        client = NotebookClient(doc, kernel_manager_class=LocalKernel, timeout=300, kernel_name="aggregate",
                                allow_errors=False, record_timing=False, resources={"metadata":{"path":str(ROOT)}})
        client.execute()
    nbformat.validate(doc)
    codes = [c for c in doc.cells if c.cell_type == "code"]
    outputs = [x for c in codes for x in c.outputs]
    images = sum("image/png" in x.get("data", {}) for x in outputs)
    stream = "\n".join(x.text for x in outputs if x.output_type == "stream")
    if any(c.execution_count is None for c in codes) or images != 2 or "PASS. Aggregate reporting only." not in stream:
        raise RuntimeError("Reporting did not complete")
    path, = [x.removeprefix("Output ") for x in stream.splitlines() if x.startswith("Output generated/")]
    folder = (ROOT/path).parent
    with zipfile.ZipFile(ROOT/path) as z:
        receipt = json.loads(z.read("checks.json"))
        if z.testzip() is not None or receipt["status"] != "PASS":
            raise ValueError("Report archive check failed")
    nbformat.write(doc, folder / "Executed_public.ipynb")
    receipt.update(python=sys.version.split()[0], code_cells=len(codes), inline_figures=images,
                   elapsed_s=round(time.monotonic()-start,2), archive=path)
    (folder/"execution.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    run()
