"""Kumo-Tabular small classifier on generated data (CPU). Weights come from the public hub into HF_HOME (/tmp)."""
import numpy as np
import torch
from sdm.models import KumoTabular

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 6)).astype(np.float32)
y = (X[:, 0] + 0.3 * rng.normal(size=200) > 0).astype(np.int64)
Xq = rng.normal(size=(20, 6)).astype(np.float32)
m = KumoTabular(task="classification", size="small", pretrained=True, device="cpu")
g = torch.Generator(device="cpu").manual_seed(0)
m.fit(torch.tensor(X), torch.tensor(y).unsqueeze(-1), generator=g)
out = m.predict(torch.tensor(Xq))
num = getattr(out, "numerical", out)
a = num.detach().float().cpu().numpy() if hasattr(num, "detach") else np.asarray(num, float)
assert a.shape[0] == 20 and np.isfinite(a).all()
print("kumo ok", a.shape)
