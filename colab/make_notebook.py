"""Dev tool (not part of the submission): pack the handout + my_submission + a dev script into one Colab notebook.
Run:  .venv/Scripts/python.exe colab/make_notebook.py kaggle_runner/backbone_profile.py [folder]  ->  colab/gdn_colab.ipynb
folder (default my_submission) is packed as my_submission/, e.g. kernel_lab to test experimental kernels.
The test runs in the background on the Colab machine, so it survives a dropped connection; cell 3 only follows its log."""
import base64
import io
import json
import pathlib
import sys
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
SUB = sys.argv[2] if len(sys.argv) > 2 else "my_submission"
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    for top, name in (("gdnbench", "gdnbench"), ("data", "data"), (SUB, "my_submission")):
        for p in sorted((ROOT / top).rglob("*")):
            skip = {"__pycache__", ".build", "build", "out"} & set(p.parts) or p.name == "score.json" or p.suffix == ".log"
            if p.is_file() and not skip:
                z.write(p, f"{name}/{p.relative_to(ROOT / top).as_posix()}")
    z.write(ROOT / "evaluate.py", "evaluate.py")
    z.write(ROOT / sys.argv[1], "dev_script.py")
blob = base64.b64encode(buf.getvalue()).decode()


def cell(src):
    return dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=src.splitlines(keepends=True))


cells = [
    cell(f'''#@title 1. Unpack the code and check the GPU (must say Tesla T4) {{ display-mode: "form" }}
import base64, io, os, zipfile
os.makedirs("/content/kaggle_gdn", exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode("{blob}"))).extractall("/content/kaggle_gdn")
%cd /content/kaggle_gdn
!nvidia-smi --query-gpu=name,memory.total --format=csv
!python -c "import torch, triton; print('torch', torch.__version__, 'triton', triton.__version__)"
'''),
    cell('''#@title 2. Download the model (about 1.7 GB, public)
from huggingface_hub import snapshot_download
print(snapshot_download("Qwen/Qwen3.5-0.8B"))
'''),
    cell('''#@title 3. Run the test (output is also saved to /content/kaggle_gdn/log.txt)
import os, subprocess, time
if not os.path.exists("log.txt"):                                  # run this cell again to keep following the same test
    test = subprocess.Popen("nohup python -u dev_script.py > log.txt 2>&1; echo TEST FINISHED >> log.txt", shell=True,
                            start_new_session=True)
    time.sleep(3)                                                   # until the log file exists
seen = 0
while True:
    text = open("log.txt", errors="replace").read()
    print(text[seen:], end="", flush=True)
    seen = len(text)
    if "TEST FINISHED" in text:
        break
    time.sleep(5)
'''),
]
nb = dict(nbformat=4, nbformat_minor=5, cells=cells,
          metadata=dict(accelerator="GPU", colab=dict(provenance=[], gpuType="T4"),
                        kernelspec=dict(name="python3", display_name="Python 3"), language_info=dict(name="python")))
out = ROOT / "colab" / "gdn_colab.ipynb"
out.write_text(json.dumps(nb), encoding="utf-8")
print(out, f"{out.stat().st_size / 1e3:.0f} KB")
