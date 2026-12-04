---
name: tabular-model-robustness
description: "Tests how cheaply attackers can evade a tabular fraud, bot or abuse model (XGBoost, LightGBM, scikit-learn) under realistic constraints, then hardens it. Use for fraud or bot model reviews."
license: MIT
metadata:
  author: Ahmad Zia (https://www.ahmadzia.com)
  version: "0.1.0"
  companion-package: tabular-model-robustness
---

# Test and harden a fraud or bot model

Accuracy does not tell you how easy a model is to get past. Measure what evasion costs an attacker, then raise that cost without breaking accuracy or inference speed.

## Step 1: Find the model and its features

Locate the training code, the saved model (XGBoost `.json`/`.ubj`, LightGBM `.txt`, joblib or pickle) and the feature pipeline. List every feature with where it comes from. Only load model files from the user's own project: joblib and pickle files can run code.

## Step 2: Write the attacker constraints with the user

For each feature, decide with the user (who knows the attacks they see):

- Can an attacker change it? Request rates, session lengths, basket composition, device fields and form timing usually yes; account age, past chargebacks, verified payment instruments and server-side IP reputation usually no.
- Direction and limits (a bot can slow down, not speed up its account's age; quantities are whole numbers).
- Rough cost per unit, in one shared unit (money, minutes, or a 1-10 effort scale), and a budget.

Save as JSON (see the package's `examples/bot-constraints.json`). Do not guess silently: state the assumptions in the report.

## Step 3: Attack

```bash
pip install "tabular-model-robustness[all]"
tabular-model-robustness attack --model MODEL --data RECENT.csv --label LABEL --constraints constraints.json --budgets 1,5,10
```

Use recent held-out data, not training data. Report the evasion rate at each budget, the median cost and the features exploited, and say these are lower bounds.

## Step 4: Harden

With a scikit-learn-style model saved with joblib:

```bash
tabular-model-robustness harden --model model.joblib --train train.csv --test test.csv --label LABEL --constraints constraints.json --budgets 1,5,10
```

Recommend the version that raises the attacker's cost most for an acceptable change in recall, false positives and latency. If dropping cheap features only moves the attack to other cheap features, recommend adding costly-to-fake signals to the feature pipeline (account history, payment verification, server-side reputation), and implement the feature only with the user's data and approval.

## Step 5: Ship carefully

Retrain with the chosen strategy in the user's pipeline, keep the old model for rollback, compare live metrics, and rerun the attack on each retrain (it belongs in CI next to accuracy tests).

## Report

Before and after: AUC, recall, false-positive rate, evasion at each budget, median attacker cost, latency and energy per prediction, and the constraint assumptions. Treat the constraint file and results as sensitive.
