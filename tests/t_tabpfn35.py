"""TabPFN 3.5 (tabpfn 10.3.0) from a LOCAL weight file, same calls as the runner (modeles_tab.tabpfn), on generated data (CPU).
Classifier, regressor (ONE checkpoint serves both, model card Prior-Labs/tabpfn_3_5) and the no-cap options used by the runner (ignore_pretraining_limits=True, memory_saving_mode="auto").
Weights: public hub, pinned revision and sha256, into HF_HOME (/tmp); never stored in the image. The hub returns a path that resolves to an extension-less blob:
the file is copied to a real "*.safetensors" name first (the loader picks the format from the file name). Study only (non-commercial licence)."""
import hashlib
import os
import shutil
from os import environ

import numpy as np
from huggingface_hub import hf_hub_download

src = hf_hub_download("Prior-Labs/tabpfn_3_5", "tabpfn-v3.5-20260909.safetensors", revision="06bf2ba35c80a92a3b9abb436b99cf49e7a0365e", user_agent="NewsChecker/1.0")
h = hashlib.sha256()
with open(src, "rb") as f:
    for b in iter(lambda: f.read(1 << 24), b""):
        h.update(b)
assert h.hexdigest() == "ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3", h.hexdigest()
d = os.path.join(environ.get("HF_HOME", "/tmp/hf"), "tabpfn35_local")
os.makedirs(d, exist_ok=True)
ck = os.path.join(d, "tabpfn-v3.5-20260909.safetensors")
shutil.copyfile(os.path.realpath(src), ck)
environ["HF_HUB_OFFLINE"] = "1"
from tabpfn import TabPFNClassifier, TabPFNRegressor  # noqa: E402

rng = np.random.default_rng(0)
X = rng.normal(size=(300, 6)).astype(np.float32)
y = (X[:, 0] + 0.3 * rng.normal(size=300) > 0).astype(int)
Xv = rng.normal(size=(40, 6)).astype(np.float32)
m = TabPFNClassifier(model_path=ck, device="cpu", random_state=0, ignore_pretraining_limits=False)
m.fit(X, y)
p = m.predict_proba(Xv)
assert p.shape == (40, 2) and np.isfinite(p).all()
print("tabpfn 3.5 classifier ok")
mc = TabPFNClassifier(model_path=ck, device="cpu", random_state=0, ignore_pretraining_limits=True, memory_saving_mode="auto")
mc.fit(X, y)
assert np.isfinite(mc.predict_proba(Xv)).all()
print("tabpfn 3.5 classifier no-cap options ok")
yr = (X[:, 0] + 0.1 * rng.normal(size=300)).astype(np.float32)
mr = TabPFNRegressor(model_path=ck, device="cpu", random_state=0, ignore_pretraining_limits=False)
mr.fit(X, yr)
pr = mr.predict(Xv)
assert pr.shape == (40,) and np.isfinite(pr).all()
print("tabpfn 3.5 regressor ok (same checkpoint)")
