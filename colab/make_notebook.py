"""Dev tool (not part of the submission): pack the handout + my_submission + a dev script into one Colab notebook.
Run:  .venv/Scripts/python.exe colab/make_notebook.py kaggle_runner/backbone_profile.py  ->  colab/gdn_colab.ipynb"""
import base64
import io
import json
import pathlib
import sys
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    for top in ("gdnbench", "data", "my_submission"):
        for p in sorted((ROOT / top).rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and ".build" not in p.parts and p.name != "score.json":
                z.write(p, p.relative_to(ROOT).as_posix())
    z.write(ROOT / "evaluate.py", "evaluate.py")
    z.write(ROOT / sys.argv[1], "dev_script.py")
blob = base64.b64encode(buf.getvalue()).decode()


def cell(src):
    return dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=src.splitlines(keepends=True))


cells = [
    cell(f'''#@title 1. Unpack the code and check the GPU (must say Tesla T4) {{ display-mode: "form" }}
import base64, io, os, zipfile
os.makedirs("/content/gdn", exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode("{blob}"))).extractall("/content/gdn")
%cd /content/gdn
!nvidia-smi --query-gpu=name,memory.total --format=csv
!python -c "import torch, triton; print('torch', torch.__version__, 'triton', triton.__version__)"
'''),
    cell('''#@title 2. Download the model (about 1.7 GB, public)
from huggingface_hub import snapshot_download
print(snapshot_download("Qwen/Qwen3.5-0.8B"))
'''),
    cell('''#@title 3. Run the test (output is also saved to /content/gdn/log.txt)
!python -u dev_script.py 2>&1 | tee log.txt
'''),
]
nb = dict(nbformat=4, nbformat_minor=5, cells=cells,
          metadata=dict(accelerator="GPU", colab=dict(provenance=[], gpuType="T4"),
                        kernelspec=dict(name="python3", display_name="Python 3"), language_info=dict(name="python")))
out = ROOT / "colab" / "gdn_colab.ipynb"
out.write_text(json.dumps(nb), encoding="utf-8")
print(out, f"{out.stat().st_size / 1e3:.0f} KB")
