"""Score functions and split thresholds for tree models (XGBoost, LightGBM, scikit-learn) and others."""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional

import numpy as np


def scorer(model: Any) -> Callable[[np.ndarray], np.ndarray]:
    """f(X) -> probability (or score) of the positive class, as float64."""
    mod = type(model).__module__
    name = type(model).__name__
    if mod.startswith("xgboost") and name == "Booster":
        return lambda X: np.asarray(model.inplace_predict(np.asarray(X, dtype=np.float32)), dtype=np.float64).reshape(len(X), -1)[:, -1]
    if mod.startswith("lightgbm") and name == "Booster":
        return lambda X: np.asarray(model.predict(np.asarray(X)), dtype=np.float64).reshape(len(X), -1)[:, -1]
    if hasattr(model, "predict_proba"):
        return lambda X: np.asarray(model.predict_proba(np.asarray(X)), dtype=np.float64)[:, 1]
    if hasattr(model, "decision_function"):
        return lambda X: np.asarray(model.decision_function(np.asarray(X)), dtype=np.float64)
    if callable(model):
        return lambda X: np.asarray(model(np.asarray(X)), dtype=np.float64)
    raise TypeError("The model needs predict_proba, decision_function, or must be callable")


def _xgb_thresholds(booster) -> Dict[int, List[float]]:
    names = booster.feature_names
    out: Dict[int, set] = {}

    def walk(n):
        if "split" in n:
            s = n["split"]
            f = names.index(s) if names and s in names else int(str(s).lstrip("f"))
            out.setdefault(f, set()).add(float(n["split_condition"]))
            for c in n.get("children", []):
                walk(c)
    for t in booster.get_dump(dump_format="json"):
        walk(json.loads(t))
    return {k: sorted(v) for k, v in out.items()}


def _lgb_thresholds(booster) -> Dict[int, List[float]]:
    out: Dict[int, set] = {}

    def walk(n):
        if "split_feature" in n:
            if n.get("decision_type", "<=") == "<=":
                out.setdefault(int(n["split_feature"]), set()).add(float(n["threshold"]))
            walk(n["left_child"])
            walk(n["right_child"])
    for t in booster.dump_model()["tree_info"]:
        walk(t["tree_structure"])
    return {k: sorted(v) for k, v in out.items()}


def _sk_thresholds(estimators) -> Dict[int, List[float]]:
    out: Dict[int, set] = {}
    for est in estimators:
        tr = est.tree_
        for f, t in zip(tr.feature, tr.threshold):
            if f >= 0:
                out.setdefault(int(f), set()).add(float(t))
    return {k: sorted(v) for k, v in out.items()}


def thresholds(model: Any) -> Optional[Dict[int, List[float]]]:
    """Split thresholds per feature index, or None when the model is not a readable tree ensemble.

    Only values that cross a threshold can change a tree ensemble's output, so these are the only
    candidate values an attack needs to try (Kantchelian et al., 2016)."""
    mod = type(model).__module__
    name = type(model).__name__
    try:
        if mod.startswith("xgboost"):
            return _xgb_thresholds(model if name == "Booster" else model.get_booster())
        if mod.startswith("lightgbm"):
            return _lgb_thresholds(model if name == "Booster" else model.booster_)
        if hasattr(model, "_predictors"):  # scikit-learn HistGradientBoosting (internal, read defensively)
            out: Dict[int, set] = {}
            for it in model._predictors:
                for pred in it:
                    nodes = pred.nodes
                    for n in nodes[~nodes["is_leaf"].astype(bool)]:
                        out.setdefault(int(n["feature_idx"]), set()).add(float(n["num_threshold"]))
            return {k: sorted(v) for k, v in out.items()}
        if hasattr(model, "tree_"):
            return _sk_thresholds([model])
        if hasattr(model, "estimators_"):
            ests = np.ravel(model.estimators_)
            if len(ests) and hasattr(ests[0], "tree_"):
                return _sk_thresholds(ests)
    except Exception:  # noqa: BLE001 - fall back to data quantiles
        return None
    return None


def feature_importance(model: Any, n: int) -> Optional[np.ndarray]:
    imp = getattr(model, "feature_importances_", None)
    if imp is not None and len(imp) == n:
        return np.asarray(imp, dtype=float)
    mod = type(model).__module__
    try:
        if mod.startswith("xgboost"):
            b = model if type(model).__name__ == "Booster" else model.get_booster()
            g = b.get_score(importance_type="gain")
            names = b.feature_names
            return np.array([g.get(names[i] if names else f"f{i}", 0.0) for i in range(n)])
        if mod.startswith("lightgbm") and type(model).__name__ == "Booster":
            return np.asarray(model.feature_importance(importance_type="gain"), dtype=float)
    except Exception:  # noqa: BLE001
        return None
    return None
