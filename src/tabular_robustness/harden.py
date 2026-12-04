"""Harden a model and measure what it costs: accuracy, robustness, and inference energy and latency.

Strategies:

* ``adversarial``: adversarial training. Attack training positives under the same constraints, add the
  evading versions with their true label, retrain; repeat. Kantchelian et al. (ICML 2016) showed large
  robustness gains for boosted trees with this "adversarial boosting".
* ``drop``: retrain without the features attackers fake most cheaply (the ones the attack used).
  Often the simplest fix, and it can make the model smaller and faster.

Every candidate is scored on held-out data (ROC AUC, recall at the threshold), attacked again, and
benchmarked with greeninfer, so the trade-off between robustness and energy is explicit.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .attack import Attacker, evaluate
from .constraints import Constraints


def _metrics(model, X, y, threshold):
    from sklearn.metrics import roc_auc_score
    p = model.predict_proba(X)[:, 1]
    pos = y == 1
    return {"auc": float(roc_auc_score(y, p)), "recall": float(np.mean(p[pos] >= threshold)) if pos.any() else None,
            "false_positive_rate": float(np.mean(p[~pos] >= threshold)) if (~pos).any() else None}


def _energy(model, X, n_threads: int = 1, quick: bool = True) -> Dict:
    try:
        from greeninfer import benchmark
    except ImportError:  # optional
        return {}
    r = benchmark(model, X, batch_sizes=(1, 1000), min_seconds=0.3 if quick else 2.0, repeats=1 if quick else 3, idle_seconds=0, n_threads=n_threads)
    by = {b.batch_size: b for b in r.results}
    return {"latency_ms_p50_batch1": by[1].latency_ms_p50, "us_per_row_batch1000": by[1000].us_per_row,
            "joules_per_1k_batch1000": by[1000].joules_per_1k, "energy_method": by[1000].energy_method}


def _size(model) -> Optional[int]:
    try:
        if type(model).__module__.startswith("xgboost"):
            return int(model.get_booster().num_boosted_rounds())
        if hasattr(model, "booster_"):
            return int(model.booster_.num_trees())
        if hasattr(model, "estimators_"):
            return int(np.size(model.estimators_))
    except Exception:  # noqa: BLE001
        return None
    return None


def adversarial_training(model: Any, X: np.ndarray, y: np.ndarray, constraints: Constraints, *, rounds: int = 2,
                         per_round: int = 500, threshold: float = 0.5, seed: int = 0) -> Any:
    """Retrain with evading copies of training positives added, for a few rounds."""
    from sklearn.base import clone
    rng = np.random.default_rng(seed)
    X_aug, y_aug = np.asarray(X, dtype=np.float64), np.asarray(y)
    current = model
    for _ in range(rounds):
        att = Attacker(current, constraints, threshold=threshold, X_ref=X)
        pos = np.flatnonzero((y_aug == 1) & (att.f(X_aug) >= threshold))
        if not len(pos):
            break
        pick = rng.choice(pos, min(per_round, len(pos)), replace=False)
        adv = [att.attack_one(X_aug[i], int(i)) for i in pick]
        rows = []
        for r in adv:
            if r.evaded:
                x = X_aug[r.index].copy()
                for name, (_, new) in r.changes.items():
                    x[constraints.names.index(name)] = new
                rows.append(x)
        if not rows:
            break
        X_aug = np.vstack([X_aug, np.asarray(rows)])
        y_aug = np.concatenate([y_aug, np.ones(len(rows), dtype=y_aug.dtype)])
        current = clone(model).fit(X_aug, y_aug)
    return current


def compare(model: Any, X_train, y_train, X_test, y_test, constraints: Constraints, *, threshold: float = 0.5,
            strategies: Sequence[str] = ("adversarial", "drop"), drop: Optional[Sequence[str]] = None,
            budgets: Optional[Sequence[float]] = None, rounds: int = 2, max_instances: int = 300, energy: bool = True,
            seed: int = 0) -> Dict:
    """Original model against hardened versions: accuracy, evasion and inference cost side by side.

    `model` may be fitted already or not; an unfitted estimator is fitted on the training data first."""
    from sklearn.base import clone
    X_train, X_test = np.asarray(X_train, dtype=np.float64), np.asarray(X_test, dtype=np.float64)
    y_train, y_test = np.asarray(y_train), np.asarray(y_test)
    try:
        from sklearn.utils.validation import check_is_fitted
        check_is_fitted(model)
    except Exception:  # noqa: BLE001 - not fitted (or not checkable): fit on the training data
        model = clone(model).fit(X_train, y_train)
    rows: List[Dict] = []

    def score(name, m, Xte, cons):
        ev = evaluate(m, Xte[y_test == 1], cons, threshold=threshold, budgets=budgets, max_instances=max_instances, seed=seed, X_ref=X_train if Xte.shape[1] == X_train.shape[1] else None)
        row = {"model": name, **_metrics(m, Xte, y_test, threshold), "evasion_rate": ev["evasion_rate"], "median_cost": ev["median_cost"],
               "curve": ev["curve"], "features_used": ev["features_used"], "trees": _size(m), "features": Xte.shape[1]}
        if energy:
            row.update(_energy(m, Xte))
        rows.append(row)
        return ev

    base_ev = score("original", model, X_test, constraints)
    if "adversarial" in strategies:
        hard = adversarial_training(model, X_train, y_train, constraints, rounds=rounds, threshold=threshold, seed=seed)
        score("adversarial training", hard, X_test, constraints)
    if "drop" in strategies:
        names = list(drop) if drop else [f for f, n in base_ev["features_used"].items() if n >= 0.2 * max(1, base_ev["evaded"])]
        if names:
            keep = [i for i, n in enumerate(constraints.names) if n not in names]
            sub = Constraints(names=[constraints.names[i] for i in keep], rules={j: constraints.rules[i] for j, i in enumerate(keep)}, budget=constraints.budget)
            if sub.mutable():
                m = clone(model).fit(X_train[:, keep], y_train)
                score(f"without {', '.join(names)}", m, X_test[:, keep], sub)
            else:
                m = clone(model).fit(X_train[:, keep], y_train)
                row = {"model": f"without {', '.join(names)}", **_metrics(m, X_test[:, keep], y_test, threshold), "evasion_rate": 0.0, "median_cost": None,
                       "curve": [], "features_used": {}, "trees": _size(m), "features": len(keep), "note": "no attacker-controlled features left"}
                if energy:
                    row.update(_energy(m, X_test[:, keep]))
                rows.append(row)
    return {"threshold": threshold, "budget": constraints.budget, "rows": rows}
