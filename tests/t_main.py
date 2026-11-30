"""Main environment: tabular libraries on generated data (CPU)."""
import os
import tempfile

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.stats
import sklearn.linear_model
import torch
import xgboost as xgb

rng = np.random.default_rng(0)
X = rng.normal(size=(2000, 12)).astype(np.float32)
y = (X[:, 0] + 0.5 * rng.normal(size=2000) > 0).astype(int)
Xv = rng.normal(size=(200, 12)).astype(np.float32)

b = xgb.train({"objective": "binary:logistic", "tree_method": "hist", "device": "cpu", "nthread": 2}, xgb.DMatrix(X, label=y), num_boost_round=20)
p = b.predict(xgb.DMatrix(Xv)); assert p.shape == (200,) and np.isfinite(p).all() and 0 <= p.min() and p.max() <= 1
q = xgb.train({"objective": "reg:quantileerror", "quantile_alpha": 0.5, "tree_method": "hist", "device": "cpu", "nthread": 2}, xgb.DMatrix(X, label=X[:, 1]), num_boost_round=20)
assert np.isfinite(q.predict(xgb.DMatrix(Xv))).all()
print("xgboost", xgb.__version__, "ok")

g = lgb.train({"objective": "binary", "num_leaves": 15, "min_data_in_leaf": 20, "num_threads": 2, "verbose": -1, "seed": 1}, lgb.Dataset(X, label=y), num_boost_round=20)
p = g.predict(Xv); assert p.shape == (200,) and np.isfinite(p).all()
print("lightgbm", lgb.__version__, "ok")

lr = sklearn.linear_model.LogisticRegression(max_iter=200).fit(X, y)
assert lr.predict_proba(Xv).shape == (200, 2)
assert np.isfinite(scipy.stats.spearmanr(X[:, 0], y)[0])

df = pd.DataFrame(X[:, :3], columns=list("abc"))
with tempfile.TemporaryDirectory() as d:
    f = os.path.join(d, "t.parquet")
    pq.write_table(pa.Table.from_pandas(df), f)
    assert pd.read_parquet(f).shape == (2000, 3)

t = torch.randn(64, 64, requires_grad=True); (t @ t).sum().backward(); assert t.grad is not None
print("main environment ok; torch", torch.__version__)
