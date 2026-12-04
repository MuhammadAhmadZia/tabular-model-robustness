"""tabular-model-robustness: how cheaply can an attacker get past your fraud or bot model?"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from .attack import evaluate
from .constraints import Constraints
from .report import format_attack, format_compare


def _load_table(path, label):
    import pandas as pd
    df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)
    if label not in df.columns:
        raise ValueError(f"No column {label!r} in {path}")
    y = df[label].to_numpy()
    X = df.drop(columns=[label])
    bad = [c for c in X.columns if not np.issubdtype(X[c].dtype, np.number)]
    if bad:
        raise ValueError(f"Non-numeric columns (encode them first): {', '.join(bad)}")
    return X.to_numpy(dtype=np.float64), y, list(X.columns)


def _load_model(path):
    from greeninfer.models import load_model
    return load_model(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="tabular-model-robustness", description="Test how cheaply an attacker can evade a tabular fraud, bot or abuse model, and harden it.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("attack", help="Evasion test under attacker constraints")
    a.add_argument("--model", required=True, help="Model file (.json/.ubj XGBoost, .txt LightGBM, .joblib, .pkl). Only load files you trust.")
    a.add_argument("--data", required=True, help="CSV or parquet with features and the label")
    a.add_argument("--label", required=True)
    a.add_argument("--constraints", required=True, help="JSON: which features the attacker controls, ranges, costs, budget")
    a.add_argument("--threshold", type=float, default=0.5)
    a.add_argument("--budgets", help="Comma-separated budgets for the evasion curve")
    a.add_argument("--max", type=int, default=500, help="Most flagged rows to attack (default 500)")
    a.add_argument("--positives-only", action="store_true", help="Attack only rows labelled positive")
    a.add_argument("--json", action="store_true")
    h = sub.add_parser("harden", help="Compare the model with hardened versions (needs a scikit-learn-style estimator)")
    h.add_argument("--model", required=True, help=".joblib or .pkl of an XGBClassifier, LGBMClassifier or scikit-learn classifier")
    h.add_argument("--train", required=True)
    h.add_argument("--test", required=True)
    h.add_argument("--label", required=True)
    h.add_argument("--constraints", required=True)
    h.add_argument("--threshold", type=float, default=0.5)
    h.add_argument("--budgets")
    h.add_argument("--strategies", default="adversarial,drop")
    h.add_argument("--drop", help="Features to drop (default: those the attack used most)")
    h.add_argument("--rounds", type=int, default=2)
    h.add_argument("--no-energy", action="store_true")
    h.add_argument("--json", action="store_true")
    d = sub.add_parser("demo", help="Run both on a built-in synthetic bot-detection dataset")
    d.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    budgets = [float(b) for b in args.budgets.split(",")] if getattr(args, "budgets", None) else None
    try:
        if args.cmd == "attack":
            X, y, names = _load_table(args.data, args.label)
            cons = Constraints.load(args.constraints, names)
            if args.positives_only:
                X = X[y == 1]
            r = evaluate(_load_model(args.model), X, cons, threshold=args.threshold, budgets=budgets, max_instances=args.max)
            if args.json:
                r = {**r, "results": [vars(x) for x in r["results"]]}
                print(json.dumps(r, default=float, indent=2))
            else:
                print(format_attack(r))
            return 0
        if args.cmd == "harden":
            from .harden import compare
            Xtr, ytr, names = _load_table(args.train, args.label)
            Xte, yte, names2 = _load_table(args.test, args.label)
            if names != names2:
                raise ValueError("Train and test files need the same feature columns")
            model = _load_model(args.model)
            if not hasattr(model, "fit") or not hasattr(model, "predict_proba"):
                raise ValueError("harden needs a scikit-learn-style classifier saved with joblib or pickle (XGBClassifier, LGBMClassifier, ...)")
            cons = Constraints.load(args.constraints, names)
            c = compare(model, Xtr, ytr, Xte, yte, cons, threshold=args.threshold, strategies=args.strategies.split(","),
                        drop=args.drop.split(",") if args.drop else None, budgets=budgets, rounds=args.rounds, energy=not args.no_energy)
            print(json.dumps(c, default=float, indent=2) if args.json else format_compare(c))
            return 0
        if args.cmd == "demo":
            from sklearn.ensemble import HistGradientBoostingClassifier
            from sklearn.model_selection import train_test_split
            from .datasets import BOT_CONSTRAINTS, FEATURES, bot_traffic
            from .harden import compare
            X, y = bot_traffic()
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
            model = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(Xtr, ytr)
            cons = Constraints.from_dict(BOT_CONSTRAINTS, FEATURES)
            c = compare(model, Xtr, ytr, Xte, yte, cons, budgets=[1, 5, 10], max_instances=200)
            print(json.dumps(c, default=float, indent=2) if args.json else "Synthetic bot-detection data (see tabular_robustness.datasets)\n" + format_compare(c))
            return 0
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
