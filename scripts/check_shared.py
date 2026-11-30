"""Check that all environments share ONE torch (and one numpy) and that only one libtorch_cuda.so exists.
Prints a report; exits 1 on any violation."""
import os
import subprocess
import sys

BASE = "/opt/v05/base/lib/python3.12/site-packages"
ENVS = ["main", "tabpfn", "kumo", "serie-a", "serie-b", "tabpfn35"]
bad = []
for n in ENVS:
    py = "/opt/v05/venvs/%s/bin/python" % n
    out = subprocess.run([py, "-c", "import torch,numpy;print(torch.__file__);print(numpy.__file__);print(torch.__version__)"],
                         capture_output=True, text=True)
    if out.returncode != 0:
        bad.append("%s: import failed: %s" % (n, out.stderr[-300:]))
        continue
    tf, nf, tv = out.stdout.split("\n")[:3]
    print("%s: torch=%s (%s) numpy=%s" % (n, tv, tf, nf))
    if not tf.startswith(BASE + "/torch/") or not nf.startswith(BASE + "/numpy/"):
        bad.append("%s: torch or numpy not taken from the shared base" % n)
    if tv != "2.7.1+cu128":
        bad.append("%s: torch version %s != 2.7.1+cu128" % (n, tv))

count = {"libtorch_cuda.so": [], "version.py@torch": []}
for root, dirs, files in os.walk("/", followlinks=False):
    if root.startswith(("/proc", "/sys", "/dev")):
        dirs[:] = []
        continue
    if "libtorch_cuda.so" in files:
        count["libtorch_cuda.so"].append(root)
    if os.path.basename(root) == "torch" and "version.py" in files and os.path.exists(os.path.join(root, "__init__.py")):
        count["version.py@torch"].append(root)
for k, v in count.items():
    print(k, len(v), v)
    if len(v) != 1:
        bad.append("%s found %d times (expected 1)" % (k, len(v)))
# informational: other CUDA copies (system toolkit vs pip wheels)
info = {}
for root, dirs, files in os.walk("/", followlinks=False):
    if root.startswith(("/proc", "/sys", "/dev")):
        dirs[:] = []
        continue
    for f in files:
        if f.startswith(("libcublas.so.12", "libcudnn.so.9", "libcudart.so.12")):
            info.setdefault(f, []).append(root)
for k in sorted(info):
    print("info", k, len(info[k]), info[k])
if bad:
    print("FAIL:", *bad, sep="\n  ")
    sys.exit(1)
print("SHARED_OK")
