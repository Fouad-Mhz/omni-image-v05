"""TabPFN v2 classifier on generated data (CPU). Weights come from the public hub into HF_HOME (/tmp)."""
import numpy as np
from huggingface_hub import hf_hub_download
from tabpfn import TabPFNClassifier

ck = hf_hub_download("Prior-Labs/TabPFN-v2-clf", "tabpfn-v2-classifier.ckpt", revision="275f19d2add9c2c0de38f9ebaded3856599fa2e7")
rng = np.random.default_rng(0)
X = rng.normal(size=(300, 6)).astype(np.float32)
y = (X[:, 0] + 0.3 * rng.normal(size=300) > 0).astype(int)
Xv = rng.normal(size=(40, 6)).astype(np.float32)
m = TabPFNClassifier(model_path=ck, device="cpu", n_estimators=2, random_state=0)
m.fit(X, y)
p = m.predict_proba(Xv)
assert p.shape == (40, 2) and np.isfinite(p).all()
print("tabpfn ok")
