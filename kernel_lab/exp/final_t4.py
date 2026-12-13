"""The whole official evaluation (kernels + end to end), then the biggest sizes, 256 decode steps and memory growth."""
import os, shutil, subprocess, sys
env = {**os.environ, "PYTHONWARNINGS": "ignore"}
shutil.move("my_submission/limits_test.py", "limits_test.py")
for cmd in (["evaluate.py", "my_submission"], ["limits_test.py"]):
    r = subprocess.run([sys.executable, "-u", *cmd], env=env)
    print("exit code", cmd[0], r.returncode, flush=True)
