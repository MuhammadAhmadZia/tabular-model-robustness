"""What an attacker can change, by how much, and at what cost.

In tabular domains the useful question is not "how close is the adversarial example" but "how much
does the attack cost the attacker" (Kireev, Kulynych and Troncoso, NDSS 2023). A bot can slow its
request rate for free but cannot make its account older; a fraudster can split an order but pays for
each extra card. Constraints describe that, per feature:

  mutable      can the attacker change it at all (default: false, so you list what they control)
  min, max     allowed range
  max_change   largest absolute change; max_change_rel: as a share of the current value
  direction    "increase", "decrease" or "both"
  integer      round to whole numbers
  cost         attacker cost per unit of change (default 1); the budget caps the total
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence


@dataclass
class FeatureRule:
    mutable: bool = False
    min: Optional[float] = None
    max: Optional[float] = None
    max_change: Optional[float] = None
    max_change_rel: Optional[float] = None
    direction: str = "both"
    integer: bool = False
    cost: float = 1.0


@dataclass
class Constraints:
    names: List[str]
    rules: Dict[int, FeatureRule] = field(default_factory=dict)
    budget: float = float("inf")

    @classmethod
    def from_dict(cls, spec: dict, names: Sequence[str]) -> "Constraints":
        names = list(names)
        rules = {}
        default_mutable = bool(spec.get("default_mutable", False))
        feats = spec.get("features", {})
        unknown = [k for k in feats if k not in names]
        if unknown:
            raise ValueError(f"Constraints name unknown features: {', '.join(unknown)}")
        for i, n in enumerate(names):
            r = feats.get(n, {})
            d = r.get("direction", "both")
            if d not in ("both", "increase", "decrease"):
                raise ValueError(f"{n}: direction must be increase, decrease or both")
            rules[i] = FeatureRule(mutable=bool(r.get("mutable", default_mutable if n not in feats else True)), min=r.get("min"), max=r.get("max"),
                                   max_change=r.get("max_change"), max_change_rel=r.get("max_change_rel"), direction=d,
                                   integer=bool(r.get("integer", False)), cost=float(r.get("cost", 1.0)))
        b = spec.get("budget")
        return cls(names=names, rules=rules, budget=float(b) if b is not None else float("inf"))

    @classmethod
    def load(cls, path: str, names: Sequence[str]) -> "Constraints":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f), names)

    def mutable(self) -> List[int]:
        return [i for i, r in self.rules.items() if r.mutable]

    def bounds(self, i: int, x0: float):
        """Range the attacker may move feature i into, starting from x0."""
        r = self.rules[i]
        lo, hi = -float("inf"), float("inf")
        if r.min is not None:
            lo = r.min
        if r.max is not None:
            hi = r.max
        if r.max_change is not None:
            lo, hi = max(lo, x0 - r.max_change), min(hi, x0 + r.max_change)
        if r.max_change_rel is not None:
            d = abs(x0) * r.max_change_rel
            lo, hi = max(lo, x0 - d), min(hi, x0 + d)
        if r.direction == "increase":
            lo = max(lo, x0)
        elif r.direction == "decrease":
            hi = min(hi, x0)
        return lo, hi

    def cost(self, i: int, x0: float, x1: float) -> float:
        return abs(x1 - x0) * self.rules[i].cost
