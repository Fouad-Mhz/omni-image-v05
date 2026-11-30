"""Time-series family A: TimesFM-3 on a generated random walk (CPU). Kronos and Timestral are external code, not packaged here:
only their Python dependencies (torch, einops, safetensors) are exercised."""
import numpy as np
import torch
import einops
import safetensors.torch
from huggingface_hub import snapshot_download
from timesfm3 import ModelConfig, TimesFM3Evaluator

d = snapshot_download("google/timesfm-3.0-pytorch", revision="43046b85ec22d584a13f8098c2ed39c889e129c2", allow_patterns=["config.json", "model.safetensors"])
rng = np.random.default_rng(0)
ctx = [np.cumsum(rng.normal(size=(1, 512)), axis=1).astype(np.float32) + 100.0 for _ in range(2)]
m = TimesFM3Evaluator(ModelConfig(checkpoint_path=d, per_core_batch_size=2, device="cpu"))
with torch.no_grad():
    outs = list(m.predict_batch(contexts=ctx, horizon=8, return_quantiles=True, use_symmetric_averaging=False))
assert len(outs) == 2
for o in outs:
    q = np.asarray(o.quantiles)
    assert q.shape[-2] == 8 and np.isfinite(q).all(), q.shape
print("timesfm3 ok", np.asarray(outs[0].quantiles).shape)
t = einops.rearrange(torch.arange(6.0), "(a b) -> a b", a=2)
assert t.shape == (2, 3) and safetensors.torch.save(dict(t=t)) is not None
