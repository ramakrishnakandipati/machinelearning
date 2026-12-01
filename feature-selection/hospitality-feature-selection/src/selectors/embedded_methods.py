"""Embedded methods: penalized linear models, tree importances and a PyTorch Group-Lasso MLP."""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from ..data.preprocessor import source_feature
from ..utils.hardware import torch_device, xgb_device
from .base import BaseSelector


class LinearPenalizedSelector(BaseSelector):
    """L1 (sparse logistic) or ElasticNet shrinkage with CV-tuned regularization strength."""

    category = "embedded"
    default_name = "linear_penalized"

    def __init__(self, penalty: str = "l1", cv: int = 3, n_cs: int = 10, l1_ratio: float = 0.5,
                 name: str | None = None, random_state: int = 42) -> None:
        if penalty not in {"l1", "elasticnet"}:
            raise ValueError("penalty must be 'l1' or 'elasticnet'")
        super().__init__(name or ("lasso_l1" if penalty == "l1" else "elasticnet"), random_state)
        self.penalty, self.cv, self.n_cs, self.l1_ratio = penalty, cv, n_cs, l1_ratio

    def _fit(self, X, y, X_val, y_val) -> None:
        l1_ratio = 1.0 if self.penalty == "l1" else self.l1_ratio
        model = LogisticRegressionCV(
            Cs=self.n_cs, cv=StratifiedKFold(self.cv, shuffle=True, random_state=self.random_state),
            solver="saga", l1_ratios=[l1_ratio], scoring="roc_auc", max_iter=3000,
            random_state=self.random_state, n_jobs=1, use_legacy_attributes=False)
        model.fit(X, y)
        coef = np.abs(model.coef_.ravel())
        self.scores_ = dict(zip(X.columns, coef.astype(float)))
        self.selected_ = X.columns[coef > 1e-6].tolist()
        self.extras_ = {"best_C": float(np.ravel(model.C_)[0]), "l1_ratio": l1_ratio}


class TreeEmbeddedSelector(BaseSelector):
    """GPU XGBoost (gain/cover) or LightGBM (gain/split) importances with a cumulative-mass cut."""

    category = "embedded"
    default_name = "tree_embedded"

    def __init__(self, backend: str = "xgboost", importance: str = "gain",
                 cumulative_mass: float = 0.90, n_estimators: int = 200,
                 name: str | None = None, random_state: int = 42) -> None:
        if backend not in {"xgboost", "lightgbm"}:
            raise ValueError("backend must be 'xgboost' or 'lightgbm'")
        if backend == "xgboost" and importance not in {"gain", "cover"}:
            raise ValueError("xgboost importance must be 'gain' or 'cover'")
        if backend == "lightgbm" and importance not in {"gain", "split"}:
            raise ValueError("lightgbm importance must be 'gain' or 'split'")
        super().__init__(name or f"{'xgb' if backend == 'xgboost' else 'lgbm'}_{importance}", random_state)
        self.backend, self.importance = backend, importance
        self.cumulative_mass, self.n_estimators = cumulative_mass, n_estimators

    def _fit(self, X, y, X_val, y_val) -> None:
        if self.backend == "xgboost":
            self.device_used_ = xgb_device()
            m = xgb.XGBClassifier(n_estimators=self.n_estimators, max_depth=4, learning_rate=0.08,
                                  subsample=0.9, colsample_bytree=0.9, tree_method="hist",
                                  device=self.device_used_, random_state=self.random_state, n_jobs=4)
            m.fit(X, y)
            score = m.get_booster().get_score(importance_type=self.importance)
            imp = pd.Series({c: score.get(c, 0.0) for c in X.columns})
        else:
            import lightgbm as lgb
            self.device_used_ = "cpu"           # pip LightGBM wheels are CPU-only
            m = lgb.LGBMClassifier(n_estimators=self.n_estimators, max_depth=-1, num_leaves=31,
                                   learning_rate=0.05, subsample=0.9, subsample_freq=1,
                                   colsample_bytree=0.9, importance_type=self.importance,
                                   random_state=self.random_state, verbose=-1, n_jobs=4)
            m.fit(X, y)
            imp = pd.Series(m.feature_importances_.astype(float), index=X.columns)
        imp = imp / max(imp.sum(), 1e-12)
        ordered = imp.sort_values(ascending=False)
        cum = ordered.cumsum()
        keep = ordered.index[: int((cum < self.cumulative_mass).sum()) + 1].tolist()
        self.selected_ = [c for c in keep if ordered[c] > 0]
        self.scores_ = imp.to_dict()
        self.extras_ = {"importance_type": self.importance, "backend": self.backend,
                        "cumulative_mass": self.cumulative_mass}


class PyTorchGroupLassoSelector(BaseSelector):
    """MLP with an L2,1 Group-Lasso penalty on the first layer's input weights (CUDA when available).

    Every raw feature (all one-hot columns of a categorical) forms one group. The penalty
    ``lam * sum_g sqrt(|g|) * ||W1[:, g]||_2`` is back-propagated with the data loss so irrelevant
    groups are driven toward zero; groups whose final norm is below ``rel_threshold * max_norm``
    are zeroed and rejected.
    """

    category = "embedded"
    default_name = "group_lasso_mlp"

    def __init__(self, lam: float = 0.01, hidden: int = 64, epochs: int = 80, lr: float = 3e-3,
                 batch_size: int = 512, rel_threshold: float = 0.10, deep_decay: float = 5e-3,
                 name: str | None = None,
                 random_state: int = 42) -> None:
        super().__init__(name, random_state)
        self.lam, self.hidden, self.epochs, self.lr = lam, hidden, epochs, lr
        self.batch_size, self.rel_threshold = batch_size, rel_threshold
        self.deep_decay = deep_decay
        self.model_ = None

    def _fit(self, X, y, X_val, y_val) -> None:
        import torch
        import torch.nn as nn
        torch.manual_seed(self.random_state)
        dev = torch_device()
        self.device_used_ = dev.type
        cols = list(X.columns)
        group_names = sorted({source_feature(c) for c in cols})
        gidx = [[i for i, c in enumerate(cols) if source_feature(c) == g] for g in group_names]
        gsize = torch.tensor([len(ix) ** 0.5 for ix in gidx], device=dev)

        d = len(cols)
        net = nn.Sequential(nn.Linear(d, self.hidden), nn.ReLU(), nn.Dropout(0.1),
                            nn.Linear(self.hidden, self.hidden // 2), nn.ReLU(),
                            nn.Linear(self.hidden // 2, 1)).to(dev)
        # weight decay on deeper layers stops them from compensating (scale invariance) for a shrunken W1
        opt = torch.optim.Adam([
            {"params": net[0].parameters(), "weight_decay": 0.0},
            {"params": list(net[3].parameters()) + list(net[5].parameters()), "weight_decay": self.deep_decay},
        ], lr=self.lr)
        Xt = torch.tensor(X.values, dtype=torch.float32, device=dev)
        yt = torch.tensor(y.values, dtype=torch.float32, device=dev)
        Xv = (torch.tensor(X_val.values, dtype=torch.float32, device=dev) if X_val is not None else None)
        bce = nn.BCEWithLogitsLoss()

        def group_norms() -> "torch.Tensor":
            w = net[0].weight                                   # (hidden, d)
            return torch.stack([w[:, ix].pow(2).sum().sqrt() for ix in gidx])

        history = {"epoch": [], "train_loss": [], "penalty": [], "val_auc": []}
        n = len(Xt)
        for ep in range(self.epochs):
            net.train()
            perm = torch.randperm(n, device=dev)
            tot = 0.0
            for i in range(0, n, self.batch_size):
                b = perm[i:i + self.batch_size]
                logits = net(Xt[b]).squeeze(1)
                pen = self.lam * (gsize * group_norms()).sum()
                loss = bce(logits, yt[b]) + pen
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss.detach()) * len(b)
            net.eval()
            with torch.no_grad():
                pen_val = float(self.lam * (gsize * group_norms()).sum())
                auc = float("nan")
                if Xv is not None:
                    auc = float(roc_auc_score(y_val.values, torch.sigmoid(net(Xv).squeeze(1)).cpu().numpy()))
            history["epoch"].append(ep + 1)
            history["train_loss"].append(tot / n)
            history["penalty"].append(pen_val)
            history["val_auc"].append(auc)

        with torch.no_grad():
            norms = group_norms().cpu().numpy()
        keep_groups = {g for g, nm in zip(group_names, norms) if nm >= self.rel_threshold * norms.max()}
        self.selected_ = [c for c in cols if source_feature(c) in keep_groups]
        gscore = dict(zip(group_names, norms.astype(float)))
        self.scores_ = {c: gscore[source_feature(c)] for c in cols}
        self.model_ = net.cpu()
        self.extras_ = {"loss_curve": history, "group_norms": gscore, "lam": self.lam,
                        "rel_threshold": self.rel_threshold}
