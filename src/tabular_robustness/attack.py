"""Cost-aware evasion attack for tabular models.

For each instance the model flags, a greedy search changes the features the attacker controls, one at
a time, choosing at each step the change that lowers the score most per unit of attacker cost (or that
gets under the decision threshold at the lowest total cost). For tree ensembles the candidate values
are just either side of the model's own split thresholds, because nothing in between can change the
prediction; for other models a quantile grid of the data is used.

The search is a heuristic: the true cheapest evasion can only be cheaper. So the evasion rates it
reports are lower bounds on how evadable the model is. Exact methods exist for tree ensembles
(Kantchelian et al., ICML 2016, mixed-integer programming) but take far longer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .constraints import Constraints
from .model import scorer, thresholds


@dataclass
class Evasion:
    index: int
    score: float
    evaded: bool
    final_score: float
    cost: float
    changes: Dict[str, tuple] = field(default_factory=dict)
    steps: int = 0


def _candidates(t_list: Optional[List[float]], grid: Optional[np.ndarray], lo: float, hi: float, integer: bool, cap: int = 256) -> np.ndarray:
    vals = []
    if t_list:
        t = np.asarray(t_list, dtype=np.float64)
        t32 = t.astype(np.float32)
        vals += [t, np.nextafter(t, np.inf), np.nextafter(t, -np.inf),
                 np.nextafter(t32, np.float32(np.inf)).astype(np.float64), np.nextafter(t32, np.float32(-np.inf)).astype(np.float64)]
    if grid is not None:
        vals.append(np.asarray(grid, dtype=np.float64))
    v = np.concatenate(vals) if vals else np.array([], dtype=np.float64)
    ends = [x for x in (lo, hi) if np.isfinite(x)]
    if ends:
        v = np.concatenate([v, np.asarray(ends, dtype=np.float64)])
    if integer:
        v = np.unique(np.concatenate([np.floor(v), np.ceil(v)]))
    v = v[(v >= lo) & (v <= hi)]
    v = np.unique(v)
    if len(v) > cap:
        v = v[np.linspace(0, len(v) - 1, cap).astype(int)]
    return v


class Attacker:
    def __init__(self, model: Any, constraints: Constraints, *, threshold: float = 0.5, X_ref: Optional[np.ndarray] = None,
                 grid_size: int = 32, max_steps: int = 20):
        self.f = scorer(model)
        self.c = constraints
        self.threshold = threshold
        self.max_steps = max_steps
        self.thr = thresholds(model) or {}
        self.grid = {}
        mutable = self.c.mutable()
        if not mutable:
            raise ValueError("No feature is mutable: say in the constraints which features the attacker controls")
        for i in mutable:
            if i not in self.thr and X_ref is not None:
                self.grid[i] = np.unique(np.quantile(np.asarray(X_ref, dtype=np.float64)[:, i], np.linspace(0, 1, grid_size)))

    def attack_one(self, x0: np.ndarray, index: int = 0) -> Evasion:
        x0 = np.asarray(x0, dtype=np.float64)
        s0 = float(self.f(x0[None, :])[0])
        if s0 < self.threshold:
            return Evasion(index, s0, False, s0, 0.0, steps=0)
        x = x0.copy()
        s = s0
        paid = {i: 0.0 for i in self.c.mutable()}
        total = 0.0
        steps = 0
        cands = {}
        for i in self.c.mutable():
            lo, hi = self.c.bounds(i, x0[i])
            cands[i] = _candidates(self.thr.get(i), self.grid.get(i), lo, hi, self.c.rules[i].integer)
        while steps < self.max_steps:
            rows, meta = [], []
            for i, vals in cands.items():
                for v in vals:
                    if v == x[i]:
                        continue
                    new_cost = total - paid[i] + self.c.cost(i, x0[i], v)
                    if new_cost > self.c.budget + 1e-12:
                        continue
                    r = x.copy()
                    r[i] = v
                    rows.append(r)
                    meta.append((i, v, new_cost))
            if not rows:
                break
            scores = self.f(np.vstack(rows))
            win = [k for k, sc in enumerate(scores) if sc < self.threshold]
            if win:
                k = min(win, key=lambda k: (meta[k][2], scores[k]))
            else:
                gains = [(s - sc) / max(meta[k][2] - total, 1e-9) if sc < s - 1e-12 else -np.inf for k, sc in enumerate(scores)]
                k = int(np.argmax(gains))
                if not np.isfinite(gains[k]):
                    break
            i, v, new_cost = meta[k]
            x[i] = v
            paid[i] = self.c.cost(i, x0[i], v)
            total = new_cost
            s = float(scores[k])
            steps += 1
            if s < self.threshold:
                break
        changes = {self.c.names[i]: (float(x0[i]), float(x[i])) for i in range(len(x)) if x[i] != x0[i]}
        return Evasion(index, s0, s < self.threshold, s, total, changes, steps)

    def attack(self, X: np.ndarray, indices: Optional[Sequence[int]] = None) -> List[Evasion]:
        X = np.asarray(X, dtype=np.float64)
        idx = range(len(X)) if indices is None else indices
        return [self.attack_one(X[i], i) for i in idx]


def evaluate(model: Any, X: np.ndarray, constraints: Constraints, *, threshold: float = 0.5, budgets: Optional[Sequence[float]] = None,
             max_instances: int = 500, seed: int = 0, X_ref: Optional[np.ndarray] = None, max_steps: int = 20) -> Dict:
    """Attack the instances the model flags and summarise how many can evade at each budget."""
    X = np.asarray(X, dtype=np.float64)
    att = Attacker(model, constraints, threshold=threshold, X_ref=X if X_ref is None else X_ref, max_steps=max_steps)
    scores = att.f(X)
    flagged = np.flatnonzero(scores >= threshold)
    rng = np.random.default_rng(seed)
    if len(flagged) > max_instances:
        flagged = np.sort(rng.choice(flagged, max_instances, replace=False))
    results = att.attack(X, flagged)
    costs = np.array([r.cost for r in results if r.evaded])
    n = len(results)
    budgets = sorted(set(budgets or ([constraints.budget] if np.isfinite(constraints.budget) else [])))
    curve = [{"budget": b, "evasion_rate": float(np.sum(costs <= b + 1e-12) / n) if n else 0.0} for b in budgets]
    used: Dict[str, int] = {}
    for r in results:
        if r.evaded:
            for f in r.changes:
                used[f] = used.get(f, 0) + 1
    return {
        "flagged": int(np.sum(scores >= threshold)), "attacked": n, "evaded": int(len(costs)),
        "evasion_rate": float(len(costs) / n) if n else 0.0, "median_cost": float(np.median(costs)) if len(costs) else None,
        "curve": curve, "features_used": dict(sorted(used.items(), key=lambda kv: -kv[1])), "threshold": threshold,
        "budget": constraints.budget, "results": results, "used_tree_thresholds": bool(att.thr),
    }
