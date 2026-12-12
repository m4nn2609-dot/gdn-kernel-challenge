"""Live progress of the gdn-runner Kaggle kernel (dev tooling, not part of the submission).
Polls `kaggle kernels logs` + status every 30 s and prints only NEW important lines; exits when the run ends."""
import json
import pathlib
import re
import subprocess
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
KAGGLE = str(ROOT / ".venv" / "Scripts" / "kaggle.exe")
SLUG = "mannbatra/gdn-runner"
KEEP = re.compile(r"correctness:|FAIL|\d+x\s*$|Error|Traceback|RESULTS|correct |FAILED|exit code|model ready|Tesla"
                  r"|^B=|regs \d+|mma in PTX|ptx unavailable|stats unavailable|dev script|LATENCY|^prefill_|^decode_|^\[e2e\]")


def run(*args):
    r = subprocess.run([KAGGLE, *args], capture_output=True, text=True)
    return r.stdout + r.stderr


seen = 0
last_state = None
t0 = time.time()
while True:
    state = run("kernels", "status", SLUG).lower().split("status")[-1].strip().strip('"').replace("kernelworkerstatus.", "")
    if state != last_state:
        print(f"status: {state}", flush=True)
        last_state = state
    try:
        entries = json.loads(run("kernels", "logs", SLUG))
        text = "".join(e.get("data", "") for e in entries if e.get("stream_name") == "stdout")
        lines = [l for l in text.splitlines() if KEEP.search(l)]
        for l in lines[seen:]:
            print(l[:300], flush=True)
        seen = max(seen, len(lines))
    except (json.JSONDecodeError, TypeError):
        pass                                    # logs not available yet (queued / starting)
    # right after a push Kaggle can still report the PREVIOUS run's final status: ignore that for 90 s
    if any(w in state for w in ("complete", "error", "cancel")) and time.time() - t0 > 90:
        print(f"DONE: {state}", flush=True)
        break
    time.sleep(30)
