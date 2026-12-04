# Changelog

## 0.1.0 (unreleased)

- First release: cost-aware evasion attack for tabular models with attacker constraints (mutable features, ranges, change limits, direction, integers, cost, budget); candidate values from the model's own split points for XGBoost, LightGBM and scikit-learn trees, forests and HistGradientBoosting, or a data grid for other models; evasion curves, median cost and features exploited; hardening by adversarial training or feature removal, compared on AUC, recall, false-positive rate, evasion and inference latency and energy (greeninfer). Built-in synthetic bot-detection demo. Tested on Python 3.9 and 3.13.
