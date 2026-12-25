"""2026 revisit of the 2023 Giskard credit-scoring case.

Design choices, deliberately different from 2023 where it matters:
- default = 1 (credit convention), so probabilities are P(default).
- Repeated stratified cross-validation instead of selecting variants on one
  200-row test set. All preprocessing, WOE encoding, resampling and
  calibration are fit inside training folds only.
- SMOTE is compared against cheaper operating-point baselines
  (class_weight and cost-based threshold tuning), because a recall gain
  with flat AUC may only be a threshold shift.
- The four weak slices named in the brief, plus fairness slices, are
  measured out-of-fold before/after.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import category_encoders as ce
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.combine import SMOTETomek
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

DATA_URL = (
    "https://raw.githubusercontent.com/Giskard-AI/examples/main/datasets/"
    "credit_scoring_classification_model_dataset/german_credit_prepared.csv"
)
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
COST_FN_FP = 5.0  # a missed default costs 5x a wrongly flagged good applicant
NUMERIC = [
    "duration_in_month", "credit_amount", "installment_as_income_perc",
    "present_residence_since", "age", "credits_this_bank",
    "people_under_maintenance", "monthly_debt_payments", "log_credit_amount",
]
CATEGORICAL = [
    "account_check_status", "credit_history", "purpose", "savings",
    "present_employment_since", "sex", "personal_status", "other_debtors",
    "property", "other_installment_plans", "housing", "job", "telephone",
    "foreign_worker", "monthly_dbt_cat", "crdt_amt_cat", "age_cat",
    "duration_cat",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """2023 domain features, as one tested function instead of copy-paste."""
    out = df.copy()
    out["monthly_debt_payments"] = out["credit_amount"] / out["duration_in_month"]
    out["log_credit_amount"] = np.log(out["credit_amount"])
    out["monthly_dbt_cat"] = pd.cut(
        out["monthly_debt_payments"], [0, 25, 50, 100, 200, 100000],
        labels=["very_low", "low", "medium", "high", "very_high"]).astype(str)
    out["crdt_amt_cat"] = pd.cut(
        out["credit_amount"], [0, 250, 1000, 2500, 4500, 1000000],
        labels=["very_low", "low", "medium", "high", "very_high"]).astype(str)
    out["age_cat"] = pd.cut(
        out["age"], [18, 25, 35, 45, 55, 100],
        labels=["student", "young", "adult", "senior", "elder"]).astype(str)
    out["duration_cat"] = pd.cut(
        out["duration_in_month"], [0, 12, 24, 36, 48, 100],
        labels=["<=1y", "1-2y", "2-3y", "3-4y", ">4y"]).astype(str)
    return out


def load_data() -> tuple[pd.DataFrame, pd.Series, str]:
    raw = pd.read_csv(DATA_URL)
    checksum = hashlib.sha256(
        pd.util.hash_pandas_object(raw, index=True).values.tobytes()
    ).hexdigest()[:16]
    y = (raw["default"] == "Default").astype(int)  # default = 1
    X = add_features(raw.drop(columns=["default"]))
    return X, y, checksum


def make_preprocessor(encoding: str) -> ColumnTransformer:
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler())])
    encoder = (ce.WOEEncoder() if encoding == "woe"
               else OneHotEncoder(handle_unknown="ignore"))
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encoder", encoder)])
    return ColumnTransformer([("num", numeric, NUMERIC),
                              ("cat", categorical, CATEGORICAL)])


def make_models() -> dict:
    return {
        "base_onehot": Pipeline([
            ("prep", make_preprocessor("onehot")),
            ("clf", LogisticRegression(max_iter=1000))]),
        "woe": Pipeline([
            ("prep", make_preprocessor("woe")),
            ("clf", LogisticRegression(max_iter=1000))]),
        "woe_class_weight": Pipeline([
            ("prep", make_preprocessor("woe")),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))]),
        "woe_smotetomek_calibrated_2023final": ImbPipeline([
            ("prep", make_preprocessor("woe")),
            ("smotetomek", SMOTETomek(sampling_strategy="minority",
                                      random_state=42)),
            ("clf", CalibratedClassifierCV(
                LogisticRegression(max_iter=1000), cv=5, method="sigmoid"))]),
    }


def expected_cost(y: np.ndarray, pred: np.ndarray) -> float:
    fn = int(((y == 1) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    return (COST_FN_FP * fn + fp) / len(y)


def best_cost_threshold(y: np.ndarray, proba: np.ndarray) -> float:
    grid = np.linspace(0.05, 0.95, 91)
    costs = [expected_cost(y, (proba >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmin(costs))])


def metrics(y: np.ndarray, proba: np.ndarray, threshold: float = 0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    precision, recall, _ = precision_recall_curve(y, proba)
    at_60 = recall[precision >= 0.60].max() \
        if (precision >= 0.60).any() else np.nan
    return {
        "roc_auc": roc_auc_score(y, proba),
        "pr_auc": average_precision_score(y, proba),
        "brier": brier_score_loss(y, proba),
        "default_precision": precision_score(y, pred, zero_division=0),
        "default_recall": recall_score(y, pred, zero_division=0),
        "recall_at_precision_0.60": float(at_60),
        "expected_cost_per_applicant": expected_cost(y, pred),
        "approval_rate": float((pred == 0).mean()),
    }


def cross_validate(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, dict]:
    """Out-of-fold probabilities averaged over repeats, per model.

    The cost-threshold variant picks its threshold on each training fold
    (inner predictions) and applies it to the held-out fold, so the
    threshold never sees test labels.
    """
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=4, random_state=30)
    models = make_models()
    oof = {name: np.zeros(len(y)) for name in models}
    oof["woe_cost_threshold"] = np.zeros(len(y))
    counts = np.zeros(len(y))
    fold_rows = []
    for fold, (tr, te) in enumerate(cv.split(X, y)):
        counts[te] += 1
        for name, model in models.items():
            fitted = clone(model).fit(X.iloc[tr], y.iloc[tr])
            proba = fitted.predict_proba(X.iloc[te])[:, 1]
            oof[name][te] += proba
            fold_rows.append({"fold": fold, "model": name,
                              **metrics(y.iloc[te].to_numpy(), proba)})
        # threshold variant reuses the plain WOE model
        woe = clone(models["woe"])
        inner = cross_val_predict(
            woe, X.iloc[tr], y.iloc[tr],
            cv=StratifiedKFold(3, shuffle=True, random_state=30),
            method="predict_proba")[:, 1]
        woe.fit(X.iloc[tr], y.iloc[tr])
        thr = best_cost_threshold(y.iloc[tr].to_numpy(), inner)
        proba_te = woe.predict_proba(X.iloc[te])[:, 1]
        oof["woe_cost_threshold"][te] += proba_te
        fold_rows.append({"fold": fold, "model": "woe_cost_threshold",
                          "threshold": thr,
                          **metrics(y.iloc[te].to_numpy(), proba_te, thr)})
    for name in oof:
        oof[name] /= counts
    folds = pd.DataFrame(fold_rows)
    summary = folds.groupby("model").agg(["mean", "std"]).round(4)
    return summary, oof


SLICES = {
    "brief: credit_history paid duly":
        lambda d: d["credit_history"] == "all credits at this bank paid back duly",
    "brief: purpose Other": lambda d: d["purpose"] == "(vacation - does not exist?)",  # prepared-data label for Other
    "brief: duration 36m": lambda d: d["duration_in_month"] == 36,
    "brief: account <0 DM": lambda d: d["account_check_status"] == "< 0 DM",
    "fairness: sex female": lambda d: d["sex"] == "female",
    "fairness: sex male": lambda d: d["sex"] == "male",
    "fairness: foreign worker yes": lambda d: d["foreign_worker"] == "yes",
    "fairness: foreign worker no": lambda d: d["foreign_worker"] == "no",
}


def slice_table(X: pd.DataFrame, y: pd.Series, oof: dict) -> pd.DataFrame:
    rows = []
    for label, mask_fn in SLICES.items():
        mask = mask_fn(X).to_numpy()
        row = {"slice": label, "n": int(mask.sum()),
               "default_rate": round(float(y[mask].mean()), 3)}
        for name in ["base_onehot", "woe_smotetomek_calibrated_2023final"]:
            if y[mask].nunique() == 2 and mask.sum() >= 20:
                m = metrics(y[mask].to_numpy(), oof[name][mask])
                row[f"{name}_recall"] = round(m["default_recall"], 3)
                row[f"{name}_precision"] = round(m["default_precision"], 3)
                row[f"{name}_approval"] = round(m["approval_rate"], 3)
        rows.append(row)
    return pd.DataFrame(rows)


def woe_scorecard(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Information value per categorical feature: the scorecard view."""
    rows = []
    for col in CATEGORICAL:
        table = pd.DataFrame({"x": X[col].astype(str), "y": y})
        grouped = table.groupby("x")["y"].agg(["sum", "count"])
        grouped["good"] = grouped["count"] - grouped["sum"]
        grouped["dist_bad"] = (grouped["sum"] + 0.5) / (y.sum() + 0.5 * len(grouped))
        grouped["dist_good"] = (grouped["good"] + 0.5) / (
            (len(y) - y.sum()) + 0.5 * len(grouped))
        grouped["woe"] = np.log(grouped["dist_good"] / grouped["dist_bad"])
        iv = float(((grouped["dist_good"] - grouped["dist_bad"])
                    * grouped["woe"]).sum())
        rows.append({"feature": col, "information_value": round(iv, 4),
                     "categories": len(grouped)})
    return pd.DataFrame(rows).sort_values(
        "information_value", ascending=False).reset_index(drop=True)


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    quantiles = np.quantile(expected, np.linspace(0, 1, bins + 1))
    quantiles[0], quantiles[-1] = -np.inf, np.inf
    e = np.histogram(expected, quantiles)[0] / len(expected)
    a = np.histogram(actual, quantiles)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(((a - e) * np.log(a / e)).sum())


def drift_simulation(X: pd.DataFrame, y: pd.Series, proba: np.ndarray) -> dict:
    """What happens to score distribution if durations/amounts shift up."""
    rng = np.random.default_rng(30)
    shifted = X.copy()
    shifted["duration_in_month"] = (
        shifted["duration_in_month"] * rng.normal(1.25, 0.05, len(X))).round()
    shifted["credit_amount"] = (
        shifted["credit_amount"] * rng.normal(1.30, 0.05, len(X))).round()
    shifted = add_features(shifted.drop(columns=[
        "monthly_debt_payments", "log_credit_amount", "monthly_dbt_cat",
        "crdt_amt_cat", "age_cat", "duration_cat"]))
    model = make_models()["woe"].fit(X, y)
    shifted_proba = model.predict_proba(shifted)[:, 1]
    return {
        "scenario": "duration +25%, credit amount +30% (simulated)",
        "score_psi": round(psi(proba, shifted_proba), 4),
        "mean_pd_before": round(float(proba.mean()), 4),
        "mean_pd_after": round(float(shifted_proba.mean()), 4),
        "note": "PSI under 0.1 stable, 0.1-0.25 watch, over 0.25 investigate",
    }


def save_figures(y: pd.Series, oof: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, proba in oof.items():
        precision, recall, _ = precision_recall_curve(y, proba)
        axes[0].plot(recall, precision, label=name)
        frac, mean_pred = calibration_curve(y, proba, n_bins=8)
        axes[1].plot(mean_pred, frac, marker="o", label=name)
    axes[0].set_xlabel("Default recall"); axes[0].set_ylabel("Default precision")
    axes[0].set_title("Precision-recall, out-of-fold")
    axes[1].plot([0, 1], [0, 1], "k--")
    axes[1].set_xlabel("Mean predicted P(default)")
    axes[1].set_ylabel("Observed default rate")
    axes[1].set_title("Calibration, out-of-fold")
    for ax in axes:
        ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "pr_and_calibration.svg")
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    X, y, checksum = load_data()
    summary, oof = cross_validate(X, y)
    summary.to_csv(RESULTS / "cv_summary.csv")
    oof_metrics = pd.DataFrame(
        {name: metrics(y.to_numpy(), p) for name, p in oof.items()}).T.round(4)
    oof_metrics.to_csv(RESULTS / "oof_metrics.csv")
    slices = slice_table(X, y, oof)
    slices.to_csv(RESULTS / "slice_metrics.csv", index=False)
    scorecard = woe_scorecard(X, y)
    scorecard.to_csv(RESULTS / "information_value.csv", index=False)
    drift = drift_simulation(X, y, oof["woe"])
    save_figures(y, oof)
    report = {
        "data_rows": int(len(y)), "default_rate": round(float(y.mean()), 3),
        "data_checksum": checksum, "cost_fn_fp_ratio": COST_FN_FP,
        "oof_metrics": oof_metrics.reset_index(names="model").to_dict("records"),
        "drift_simulation": drift,
        "top_information_value": scorecard.head(5).to_dict("records"),
    }
    (RESULTS / "summary.json").write_text(json.dumps(report, indent=2))
    print(oof_metrics)
    print(slices)
    print(scorecard.head(8))
    print(drift)


if __name__ == "__main__":
    main()
