import json

import numpy as np
import pytest

from tabular_robustness import Attacker, Constraints, adversarial_training, compare, evaluate, format_attack, format_compare, scorer, thresholds
from tabular_robustness.cli import main
from tabular_robustness.datasets import BOT_CONSTRAINTS, FEATURES, bot_traffic

rng = np.random.default_rng(0)
X3 = rng.random((600, 3))
y3 = (X3[:, 0] > 0.5).astype(int)
NAMES = ["a", "b", "c"]


def test_constraints_parse_and_bounds():
    c = Constraints.from_dict({"budget": 5, "features": {"a": {"min": 0, "max": 10, "direction": "decrease", "cost": 2}, "b": {"max_change": 1}, "c": {"mutable": False}}}, NAMES)
    assert c.mutable() == [0, 1]
    assert c.bounds(0, 4.0) == (0, 4.0)
    assert c.bounds(1, 3.0) == (2.0, 4.0)
    assert c.cost(0, 4.0, 1.0) == 6.0
    rel = Constraints.from_dict({"features": {"a": {"max_change_rel": 0.5, "direction": "increase"}}}, NAMES)
    assert rel.bounds(0, 10.0) == (10.0, 15.0)
    assert Constraints.from_dict({"default_mutable": True}, NAMES).mutable() == [0, 1, 2]
    with pytest.raises(ValueError, match="unknown features"):
        Constraints.from_dict({"features": {"zzz": {}}}, NAMES)
    with pytest.raises(ValueError, match="direction"):
        Constraints.from_dict({"features": {"a": {"direction": "up"}}}, NAMES)


def test_thresholds_from_each_library():
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier
    stump = DecisionTreeClassifier(max_depth=1).fit(X3, y3)
    t = thresholds(stump)
    assert list(t) == [0] and abs(t[0][0] - 0.5) < 0.02
    assert 0 in thresholds(RandomForestClassifier(n_estimators=3, max_depth=2, random_state=0).fit(X3, y3))
    assert 0 in thresholds(HistGradientBoostingClassifier(max_iter=3).fit(X3, y3))
    xgb = pytest.importorskip("xgboost")
    tx = thresholds(xgb.XGBClassifier(n_estimators=2, max_depth=1).fit(X3, y3))
    assert abs(tx[0][0] - 0.5) < 0.02
    lgb = pytest.importorskip("lightgbm")
    tl = thresholds(lgb.LGBMClassifier(n_estimators=2, num_leaves=2, verbose=-1).fit(X3, y3))
    assert abs(tl[0][0] - 0.5) < 0.02
    assert thresholds(lambda X: X[:, 0]) is None


def test_exact_minimum_cost_on_a_stump():
    from sklearn.tree import DecisionTreeClassifier
    stump = DecisionTreeClassifier(max_depth=1).fit(X3, y3)
    t = thresholds(stump)[0][0]
    c = Constraints.from_dict({"features": {"a": {"direction": "decrease"}}}, NAMES)
    x = np.array([0.9, 0.3, 0.3])
    r = Attacker(stump, c).attack_one(x)
    assert r.evaded
    assert r.cost == pytest.approx(0.9 - t, abs=1e-6)
    assert set(r.changes) == {"a"}
    # Budget below that cost: no evasion.
    c.budget = 0.9 - t - 0.01
    assert not Attacker(stump, c).attack_one(x).evaded


@pytest.mark.parametrize("lib", ["xgboost", "lightgbm"])
def test_float32_and_strict_thresholds(lib):
    m = pytest.importorskip(lib)
    model = m.XGBClassifier(n_estimators=1, max_depth=1, learning_rate=1.0) if lib == "xgboost" else m.LGBMClassifier(n_estimators=1, num_leaves=2, learning_rate=1.0, verbose=-1)
    model.fit(X3, y3)
    c = Constraints.from_dict({"features": {"a": {"direction": "decrease"}}}, NAMES)
    att = Attacker(model, c)
    x = np.array([0.95, 0.5, 0.5])
    s0 = att.f(x[None, :])[0]
    r = att.attack_one(x)
    assert r.evaded and r.final_score < 0.5 <= s0
    t = thresholds(model)[0][0]
    assert r.cost == pytest.approx(0.95 - t, abs=1e-5)


def test_grid_for_non_tree_models_and_constraints_hold():
    f = lambda X: 1 / (1 + np.exp(-20 * (X[:, 0] + X[:, 1] - 1.0)))  # noqa: E731
    c = Constraints.from_dict({"budget": 0.5, "features": {"a": {"direction": "decrease", "min": 0.2}, "b": {"integer": True}, "c": {"mutable": False}}}, NAMES)
    att = Attacker(f, c, X_ref=X3)
    assert att.thr == {} and 0 in att.grid
    X = rng.random((50, 3)) + np.array([0.4, 0.4, 0])
    for r in att.attack(X):
        assert r.cost <= 0.5 + 1e-9
        assert "c" not in r.changes
        if "a" in r.changes:
            old, new = r.changes["a"]
            assert new <= old and new >= 0.2
        if "b" in r.changes:
            assert float(r.changes["b"][1]).is_integer()
    with pytest.raises(ValueError, match="No feature is mutable"):
        Attacker(f, Constraints.from_dict({}, NAMES))


def test_evaluate_on_bot_data():
    from sklearn.ensemble import HistGradientBoostingClassifier
    X, y = bot_traffic(3000, seed=1)
    m = HistGradientBoostingClassifier(max_iter=100, random_state=0).fit(X, y)
    c = Constraints.from_dict(BOT_CONSTRAINTS, FEATURES)
    r = evaluate(m, X[y == 1], c, budgets=[0.5, 1, 5, 10], max_instances=80)
    rates = [p["evasion_rate"] for p in r["curve"]]
    assert rates == sorted(rates) and rates[-1] > 0.5
    assert r["attacked"] == 80 and r["used_tree_thresholds"]
    assert "account_age_days" not in r["features_used"] and "failed_logins" not in r["features_used"]
    for x in r["results"]:
        for name, (a, b) in x.changes.items():
            rule = BOT_CONSTRAINTS["features"][name]
            if rule.get("direction") == "decrease":
                assert b <= a
            if rule.get("direction") == "increase":
                assert b >= a
    txt = format_attack(r)
    assert "Evaded:" in txt and "lower bounds" in txt


def test_adversarial_training_raises_attacker_cost():
    xgb = pytest.importorskip("xgboost")
    X, y = bot_traffic(3000, seed=2)
    Xte, yte = bot_traffic(1500, seed=3)
    m = xgb.XGBClassifier(n_estimators=60, max_depth=3, n_jobs=1)
    m.fit(X, y)
    c = Constraints.from_dict(BOT_CONSTRAINTS, FEATURES)
    before = evaluate(m, Xte[yte == 1], c, budgets=[1], max_instances=100)
    hard = adversarial_training(m, X, y, c, rounds=2, per_round=300)
    after = evaluate(hard, Xte[yte == 1], c, budgets=[1], max_instances=100)
    assert after["curve"][0]["evasion_rate"] < before["curve"][0]["evasion_rate"]
    assert (after["median_cost"] or 99) > before["median_cost"]


def test_compare_rows_with_energy():
    from sklearn.ensemble import HistGradientBoostingClassifier
    X, y = bot_traffic(2000, seed=4)
    Xte, yte = bot_traffic(800, seed=5)
    c = Constraints.from_dict(BOT_CONSTRAINTS, FEATURES)
    r = compare(HistGradientBoostingClassifier(max_iter=50, random_state=0), X, y, Xte, yte, c, budgets=[1, 10], max_instances=40, rounds=1)
    names = [row["model"] for row in r["rows"]]
    assert names[0] == "original" and names[1] == "adversarial training" and names[2].startswith("without ")
    assert all(0.5 < row["auc"] <= 1 for row in r["rows"])
    pytest.importorskip("greeninfer")
    assert "joules_per_1k_batch1000" in r["rows"][0]
    assert "Robustness, accuracy and inference cost" in format_compare(r)
    nothing_left = compare(HistGradientBoostingClassifier(max_iter=20).fit(X, y), X, y, Xte, yte,
                           Constraints.from_dict({"features": {"mouse_events": {"direction": "increase"}}}, FEATURES),
                           strategies=["drop"], drop=["mouse_events"], max_instances=20, energy=False)
    assert nothing_left["rows"][-1].get("note") == "no attacker-controlled features left"


def test_cli(tmp_path, capsys):
    pd = pytest.importorskip("pandas")
    xgb = pytest.importorskip("xgboost")
    joblib = pytest.importorskip("joblib")
    X, y = bot_traffic(1500, seed=6)
    df = pd.DataFrame(X, columns=FEATURES)
    df["is_bot"] = y
    df.to_csv(tmp_path / "train.csv", index=False)
    df.iloc[:600].to_csv(tmp_path / "test.csv", index=False)
    (tmp_path / "c.json").write_text(json.dumps(BOT_CONSTRAINTS))
    m = xgb.XGBClassifier(n_estimators=30, max_depth=3, n_jobs=1).fit(X, y)
    m.get_booster().save_model(str(tmp_path / "m.json"))
    assert main(["attack", "--model", str(tmp_path / "m.json"), "--data", str(tmp_path / "test.csv"), "--label", "is_bot", "--constraints", str(tmp_path / "c.json"), "--budgets", "1,5", "--max", "40"]) == 0
    assert "Evaded:" in capsys.readouterr().out
    assert main(["attack", "--model", str(tmp_path / "m.json"), "--data", str(tmp_path / "test.csv"), "--label", "is_bot", "--constraints", str(tmp_path / "c.json"), "--max", "10", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["attacked"] == 10
    joblib.dump(m, tmp_path / "m.joblib")
    assert main(["harden", "--model", str(tmp_path / "m.joblib"), "--train", str(tmp_path / "train.csv"), "--test", str(tmp_path / "test.csv"), "--label", "is_bot", "--constraints", str(tmp_path / "c.json"), "--strategies", "drop", "--no-energy"]) == 0
    assert "without" in capsys.readouterr().out
    assert main(["harden", "--model", str(tmp_path / "m.json"), "--train", str(tmp_path / "train.csv"), "--test", str(tmp_path / "test.csv"), "--label", "is_bot", "--constraints", str(tmp_path / "c.json")]) == 2
    assert main(["attack", "--model", str(tmp_path / "m.json"), "--data", str(tmp_path / "test.csv"), "--label", "nope", "--constraints", str(tmp_path / "c.json")]) == 2
