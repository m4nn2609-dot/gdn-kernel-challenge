"""Run evaluate.py on a Kaggle T4 from this laptop.  (Dev tooling only, NOT part of the submission.)

Usage (from the project root):
    .venv\\Scripts\\python.exe kaggle_runner\\run_on_kaggle.py --slots gated_rmsnorm --kernels-only --quick

Every argument is passed straight to `python evaluate.py my_submission ...` on Kaggle.

How it works:
  1. Packs every file in my_submission/ (base64) into one Python script.
  2. Pushes that script as a private Kaggle kernel "gdn-runner" (GPU T4, internet on), with the
     dataset mannbatra/my-work attached (it holds gdnbench/, evaluate.py, data/).
  3. On Kaggle the script: copies the handout, writes my_submission/, downloads Qwen3.5-0.8B, runs evaluate.py.
  4. Here we wait until it finishes, download the log + score.json into kaggle_runner/out/, and print the log.
Needs the Kaggle API token in ~/.kaggle (never read by this script).
"""
import base64
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
SUB = pathlib.Path(os.environ.get("GDN_SUB", ROOT / "my_submission"))   # GDN_SUB: test another copy
HERE = ROOT / "kaggle_runner"
BUILD = HERE / "build"
OUT = HERE / "out"
KAGGLE = str(ROOT / ".venv" / "Scripts" / "kaggle.exe")
USER = "mannbatra"
NAME = "gdn-runner"
SLUG = f"{USER}/{NAME}"
DATASET = f"{USER}/my-work"

REMOTE = r'''
import base64, glob, os, shutil, subprocess, sys
FILES = __FILES__
ARGS = __ARGS__
SCRIPT = __SCRIPT__

def log(*a):
    print(*a, flush=True)

src = os.path.dirname(sorted(glob.glob("/kaggle/input/**/evaluate.py", recursive=True))[0])
work = "/kaggle/working/gdn"
shutil.copytree(src, work, dirs_exist_ok=True)
sub = os.path.join(work, "my_submission")
shutil.rmtree(sub, ignore_errors=True)
for rel, b64 in FILES.items():
    p = os.path.join(sub, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as f:
        f.write(base64.b64decode(b64))
log("submission files:", sorted(FILES))
subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"])
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen3.5-0.8B")
if SCRIPT is not None:                         # --script mode: run a dev script instead of evaluate.py
    with open(os.path.join(work, "_devscript.py"), "w") as f:
        f.write(base64.b64decode(SCRIPT).decode())
    log("running dev script")
    r = subprocess.run([sys.executable, "-u", "_devscript.py"], cwd=work)
else:
    log("model ready; running: evaluate.py my_submission", *ARGS)
    r = subprocess.run([sys.executable, "-u", "evaluate.py", "my_submission", *ARGS], cwd=work)
for cand in (os.path.join(sub, "score.json"), os.path.join(work, "score.json")):
    if os.path.exists(cand):
        shutil.copy(cand, "/kaggle/working/score.json")
        break
shutil.rmtree(work, ignore_errors=True)       # keep the kernel output small
log("evaluate.py exit code:", r.returncode)
'''


def kaggle(*args, check=True):
    r = subprocess.run([KAGGLE, *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        sys.exit(f"kaggle {' '.join(args)} failed:\n{r.stdout}\n{r.stderr}")
    return r.stdout + r.stderr


def build(eval_args):
    files = {}
    for p in sorted(SUB.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and ".build" not in p.parts:
            files[p.relative_to(SUB).as_posix()] = base64.b64encode(p.read_bytes()).decode()
    shutil.rmtree(BUILD, ignore_errors=True)
    BUILD.mkdir(parents=True)
    script = None
    if eval_args and eval_args[0] == "--script":          # run_on_kaggle.py --script path/to/dev_script.py
        script = base64.b64encode(pathlib.Path(eval_args[1]).read_bytes()).decode()
        eval_args = []
    code = (REMOTE.replace("__FILES__", repr(files)).replace("__ARGS__", repr(list(eval_args)))
            .replace("__SCRIPT__", repr(script)))
    (BUILD / "run.py").write_text(code, encoding="utf-8")
    meta = dict(id=SLUG, title=NAME, code_file="run.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=True, enable_internet=True,
                dataset_sources=[DATASET], competition_sources=[], kernel_sources=[])
    (BUILD / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("packed:", ", ".join(files))


def wait():
    t0 = time.time()
    while True:
        s = kaggle("kernels", "status", SLUG, check=False).lower()
        state = s.split("status")[-1].strip().strip('"')
        print(f"[{int(time.time() - t0):4d}s] {state}", flush=True)
        if "has status" in s and any(w in state for w in ("complete", "error", "cancel")):   # a network error is not one
            return s
        time.sleep(30)


def fetch():
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    kaggle("kernels", "output", SLUG, "-p", str(OUT), "-o", "-q", check=False)
    for f in OUT.glob("*.log"):
        try:
            lines = json.loads(f.read_text(encoding="utf-8"))
            text = "".join(x.get("data", "") for x in lines)
        except json.JSONDecodeError:
            text = f.read_text(encoding="utf-8")
        (OUT / "log.txt").write_text(text, encoding="utf-8")
        print(text)


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")       # Windows console (cp1252) can't print some log characters
    if sys.argv[1:] != ["--watch"]:                # --watch: only wait for the run that is already on Kaggle
        build(sys.argv[1:])
    while sys.argv[1:] != ["--watch"]:                                     # Kaggle allows 2 GPU sessions at once; a push over that is refused
        msg = kaggle("kernels", "push", "-p", str(BUILD), "--accelerator", "NvidiaTeslaT4", check=False)
        print(msg.strip(), flush=True)
        if "successfully pushed" in msg:
            break
        if "session count" not in msg:
            sys.exit("push failed")
        time.sleep(30)
    time.sleep(15)
    final = wait()
    fetch()
    print("FINAL STATUS:", final.strip())
    print("results in:", OUT)
