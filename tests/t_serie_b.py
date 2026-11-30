"""Time-series family B: Chronos-2 and t0-gamma on generated random walks (CPU). Weights come from the public hub into HF_HOME (/tmp)."""
import numpy as np
import torch
from chronos import Chronos2Pipeline
from t0 import T0Forecaster

rng = np.random.default_rng(0)
walk = lambda n: np.cumsum(rng.normal(size=n)).astype(np.float32) + 100.0

p = Chronos2Pipeline.from_pretrained("amazon/chronos-2", revision="29ec3766d36d6f73f0696f85560a422f50e8498c", device_map="cpu")
qs, mean = p.predict_quantiles([torch.tensor(walk(300))[None, :], torch.tensor(walk(300))[None, :]], prediction_length=8, quantile_levels=[0.1, 0.5, 0.9])
assert len(qs) == 2 and tuple(qs[0].shape) == (1, 8, 3) and torch.isfinite(qs[0]).all()
print("chronos-2 ok", tuple(qs[0].shape))

m = T0Forecaster.from_pretrained("theforecastingcompany/t0-gamma", revision="fef67abad3eed4f227c7b536a6e8ee4e9ab1080d").eval()
ctx = torch.tensor(np.stack([walk(256), walk(256)]))
with torch.no_grad():
    out = m.predict(ctx, horizon=8, quantile_levels=[0.1, 0.5, 0.9])
assert tuple(out.quantiles.shape) == (2, 8, 3) and torch.isfinite(out.quantiles).all()
print("t0-gamma ok", tuple(out.quantiles.shape))
