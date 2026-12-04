"""Readable output."""

from __future__ import annotations

from typing import Dict


def _pct(x):
    return "n/a" if x is None else f"{x:.0%}"


def format_attack(r: Dict, examples: int = 3) -> str:
    L = ["Evasion test", f"Flagged by the model: {r['flagged']} (attacked {r['attacked']}); threshold {r['threshold']:g}" + (f", attacker budget {r['budget']:g}" if r['budget'] != float('inf') else "")]
    L.append(f"Evaded: {r['evaded']} of {r['attacked']} ({_pct(r['evasion_rate'])})" + (f", median attacker cost {r['median_cost']:.3g}" if r['median_cost'] is not None else ""))
    if r["curve"]:
        L.append("At each budget: " + ", ".join(f"{c['budget']:g}: {_pct(c['evasion_rate'])}" for c in r["curve"]))
    if r["features_used"]:
        L.append("Features changed in successful evasions: " + ", ".join(f"{k} ({v})" for k, v in r["features_used"].items()))
    shown = [x for x in r["results"] if x.evaded][:examples]
    if shown:
        L.append("Examples:")
        for x in shown:
            ch = "; ".join(f"{k} {a:g} -> {b:g}" for k, (a, b) in x.changes.items())
            L.append(f"  row {x.index}: score {x.score:.3f} -> {x.final_score:.3f} at cost {x.cost:.3g} ({ch})")
    L.append("")
    L.append("These rates are lower bounds: the search is greedy, so a determined attacker may do better." + ("" if r["used_tree_thresholds"] else " The model's split points were not readable, so a grid of data values was searched."))
    return "\n".join(L)


def format_compare(c: Dict) -> str:
    L = ["Robustness, accuracy and inference cost", ""]
    head = f"  {'model':<34} {'AUC':>6} {'recall':>7} {'evaded':>7} {'median cost':>12} {'ms/pred':>8} {'J/1k rows':>10}"
    L.append(head)
    for r in c["rows"]:
        mc = f"{r['median_cost']:.3g}" if r.get("median_cost") is not None else "-"
        ms = f"{r['latency_ms_p50_batch1']:.3f}" if r.get("latency_ms_p50_batch1") is not None else "-"
        j = f"{r['joules_per_1k_batch1000']:.4f}" if r.get("joules_per_1k_batch1000") is not None else "-"
        L.append(f"  {r['model'][:34]:<34} {r['auc']:>6.3f} {_pct(r['recall']):>7} {_pct(r['evasion_rate']):>7} {mc:>12} {ms:>8} {j:>10}")
    for r in c["rows"]:
        if r.get("curve"):
            L.append(f"  {r['model'][:34]}: evaded at budget " + ", ".join(f"{x['budget']:g} = {_pct(x['evasion_rate'])}" for x in r["curve"]))
    L.append("")
    L.append("Higher median cost means the attacker must spend more to get through. If dropping a feature only moves attacks to other cheap features, the model needs signals that are costly to fake.")
    return "\n".join(L)
