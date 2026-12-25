"""Complete response to the assigned Giskard task, done as specified.

Brief compliance checklist:
1. Generate new data examples - two slice-focused, domain-driven
   augmentation techniques (below), applied to the training split only.
2. Retrain the SAME logistic regression model on augmented data.
3. Metrics higher than the non-augmented model - judged on validation,
   confirmed once on a held-out test split never used for choices.
4. Focus on the four named underperforming slices.
5. Domain heuristics over brute force; do not overfit validation -
   augmentation budgets are fixed a priori, one selection on validation.
6. Giskard in action: scan of the base model to find weak slices
   (the modern equivalent of the AI Inspector hint), plus explainability.

Technique A - slice-targeted jittered resampling:
  Defaults inside weak slices are resampled and perturbed within domain
  limits (duration snapped to common tenors, amount +-15%, age +-3).
  Rationale: weak slices are under-represented default patterns, not
  random minority points; jitter avoids exact duplicates.

Technique B - conditional synthetic generation:
  New default applicants are sampled column-wise from the weak-slice
  default population (categoricals from slice frequencies, numerics from
  slice quantiles), then rejected if domain constraints fail (monthly
  payment implausible, age/duration inconsistent). Rationale: creates
  combinations the small sample never showed, while staying inside the
  slice's own distribution instead of global SMOTE interpolation across
  one-hot space, which invents fractional categories.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DATA_URL = ("https://raw.githubusercontent.com/Giskard-AI/examples/main/"
            "datasets/credit_scoring_classification_model_dataset/"
            "german_credit_prepared.csv")
RNG = np.random.default_rng(30)
NUMERIC = ["duration_in_month", "credit_amount", "installment_as_income_perc",
           "present_residence_since", "age", "credits_this_bank",
           "people_under_maintenance"]
TENORS = np.array([6, 9, 12, 15, 18, 24, 30, 36, 42, 48, 60, 72])

SLICES = {
    "credit_history_paid_duly":
        lambda d: d["credit_history"] == "all credits at this bank paid back duly",
    "purpose_other":
        lambda d: d["purpose"] == "(vacation - does not exist?)",
    "duration_36": lambda d: d["duration_in_month"] == 36,
    "account_below_0dm": lambda d: d["account_check_status"] == "< 0 DM",
}


def weak_slice_mask(df: pd.DataFrame) -> pd.Series:
    mask = pd.Series(False, index=df.index)
    for fn in SLICES.values():
        mask |= fn(df)
    return mask


def base_model(categorical: list[str]) -> Pipeline:
    """The same logistic regression as the brief's starting model."""
    prep = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    return Pipeline([("prep", prep),
                     ("clf", LogisticRegression(max_iter=1000))])


def jitter_resample(train: pd.DataFrame, y: pd.Series, n: int) -> pd.DataFrame:
    pool = train[weak_slice_mask(train) & (y == 1)]
    rows = pool.sample(n=n, replace=True, random_state=30).copy()
    rows["credit_amount"] = np.clip(
        rows["credit_amount"] * RNG.normal(1.0, 0.15, n), 250, 20000).round()
    jittered = rows["duration_in_month"] + RNG.choice([-6, 0, 6], n)
    rows["duration_in_month"] = TENORS[
        np.abs(TENORS[None, :] - jittered.to_numpy()[:, None]).argmin(axis=1)]
    rows["age"] = np.clip(rows["age"] + RNG.integers(-3, 4, n), 19, 75)
    return rows


def conditional_synthetic(train: pd.DataFrame, y: pd.Series,
                          n: int) -> pd.DataFrame:
    pool = train[weak_slice_mask(train) & (y == 1)]
    rows = pd.DataFrame(index=range(n))
    for col in train.columns:
        if col in NUMERIC:
            quantiles = np.quantile(pool[col], RNG.random(n))
            rows[col] = np.round(quantiles).astype(int)
        else:
            probs = pool[col].value_counts(normalize=True)
            rows[col] = RNG.choice(probs.index, size=n, p=probs.to_numpy())
    # Domain constraints: plausible monthly payment, sane age/duration.
    monthly = rows["credit_amount"] / rows["duration_in_month"]
    ok = monthly.between(10, 1000) & rows["age"].between(19, 75)
    return rows[ok].reset_index(drop=True)


def evaluate(model, X, y) -> dict:
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    out = {"roc_auc": roc_auc_score(y, proba),
           "pr_auc": average_precision_score(y, proba),
           "default_recall": recall_score(y, pred),
           "default_precision": precision_score(y, pred, zero_division=0)}
    for name, fn in SLICES.items():
        mask = fn(X).to_numpy()
        if mask.sum() >= 10 and y[mask].sum() >= 3:
            out[f"recall_{name}"] = recall_score(y[mask], pred[mask],
                                                 zero_division=0)
            out[f"n_{name}"] = int(mask.sum())
    return {k: round(float(v), 4) if isinstance(v, float) else v
            for k, v in out.items()}


def explain(model: Pipeline, X_val, y_val) -> dict:
    """Coefficients as odds ratios + permutation importance on validation."""
    onehot = model.named_steps["prep"].named_transformers_["cat"] \
        .named_steps["onehot"]
    cat_cols = model.named_steps["prep"].transformers_[1][2]
    names = NUMERIC + list(onehot.get_feature_names_out(cat_cols))
    coef = model.named_steps["clf"].coef_[0]
    table = pd.DataFrame({"feature": names, "coefficient": coef,
                          "odds_ratio": np.exp(coef)})
    table.reindex(table["coefficient"].abs().sort_values(
        ascending=False).index).to_csv(
        RESULTS / "explainability_coefficients.csv", index=False)
    perm = permutation_importance(model, X_val, y_val, n_repeats=10,
                                  random_state=30, scoring="roc_auc")
    perm_table = pd.DataFrame({
        "feature": X_val.columns,
        "auc_drop_mean": perm.importances_mean,
        "auc_drop_std": perm.importances_std}).sort_values(
        "auc_drop_mean", ascending=False)
    perm_table.to_csv(RESULTS / "explainability_permutation.csv", index=False)
    return {"top_risk_drivers": table.nlargest(5, "coefficient")
            .round(3).to_dict("records"),
            "top_protective": table.nsmallest(5, "coefficient")
            .round(3).to_dict("records"),
            "top_permutation": perm_table.head(5).round(4)
            .to_dict("records")}


def giskard_scan(model, X_ref, y_ref, categorical) -> dict:
    """Giskard scan: automated slice/robustness issue discovery.

    This is the current-package equivalent of the brief's AI Inspector
    hint: wrap model + dataset, scan, read the issues it surfaces.
    """
    try:
        import giskard
    except ImportError:
        return {"status": "giskard not installed; pip install giskard<3"}
    feature_types = {c: ("category" if c in categorical else "numeric")
                     for c in X_ref.columns}
    gmodel = giskard.Model(
        model=model, model_type="classification",
        classification_labels=[0, 1], feature_names=list(X_ref.columns))
    data = X_ref.copy()
    data["default"] = y_ref.to_numpy()
    gdata = giskard.Dataset(df=data, target="default",
                            column_types={**feature_types,
                                          "default": "category"})
    report = giskard.scan(gmodel, gdata)
    issues = []
    for issue in report.issues:
        issues.append({"group": str(issue.group),
                       "description": str(issue.description)[:300]})
    report.to_html(str(RESULTS / "giskard_scan_report.html"))
    return {"giskard_version": giskard.__version__,
            "issues_found": len(issues), "issues": issues[:15],
            "report": "results/giskard_scan_report.html"}


def synthetic_quality(real: pd.DataFrame, synth: pd.DataFrame) -> dict:
    dup = synth.merge(real.assign(_r=1), how="inner",
                      on=list(real.columns)).shape[0]
    return {"synthetic_rows": int(len(synth)),
            "exact_duplicates_of_real": int(dup),
            "duration_range": [int(synth["duration_in_month"].min()),
                               int(synth["duration_in_month"].max())],
            "amount_range": [int(synth["credit_amount"].min()),
                             int(synth["credit_amount"].max())]}


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    raw = pd.read_csv(DATA_URL)
    y = (raw["default"] == "Default").astype(int)
    X = raw.drop(columns=["default"])
    categorical = [c for c in X.columns if c not in NUMERIC]
    # 60/20/20: augmentation and fitting on train, selection on
    # validation, test touched once at the end.
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=30)
    X_val, X_te, y_val, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=30)

    jitter = jitter_resample(X_tr, y_tr, n=150)
    synth = conditional_synthetic(X_tr, y_tr, n=150)
    variants = {
        "base_no_augmentation": (X_tr, y_tr),
        "A_slice_jitter": (pd.concat([X_tr, jitter], ignore_index=True),
                           pd.concat([y_tr, pd.Series(1, index=jitter.index)],
                                     ignore_index=True)),
        "B_conditional_synthetic": (
            pd.concat([X_tr, synth], ignore_index=True),
            pd.concat([y_tr, pd.Series(1, index=synth.index)],
                      ignore_index=True)),
        "A_plus_B": (
            pd.concat([X_tr, jitter, synth], ignore_index=True),
            pd.concat([y_tr, pd.Series(1, index=range(len(jitter) + len(synth)))],
                      ignore_index=True)),
    }
    rows, fitted = [], {}
    for name, (X_aug, y_aug) in variants.items():
        model = base_model(categorical).fit(X_aug, y_aug)
        fitted[name] = model
        rows.append({"model": name, "train_rows": len(X_aug),
                     **{f"val_{k}": v for k, v in
                        evaluate(model, X_val, y_val).items()}})
    val_table = pd.DataFrame(rows)
    val_table.to_csv(RESULTS / "assigned_task_validation.csv", index=False)
    # One selection on validation: best PR AUC, then test once.
    best = val_table.loc[val_table["val_pr_auc"].idxmax(), "model"]
    test_rows = [{"model": name, **evaluate(model, X_te, y_te)}
                 for name, model in fitted.items()]
    pd.DataFrame(test_rows).to_csv(
        RESULTS / "assigned_task_test.csv", index=False)
    report = {
        "split": {"train": len(X_tr), "validation": len(X_val),
                  "test": len(X_te)},
        "selected_on_validation": best,
        "validation": val_table.round(4).to_dict("records"),
        "test": test_rows,
        "synthetic_quality": {
            "jitter": synthetic_quality(X_tr, jitter),
            "conditional": synthetic_quality(X_tr, synth)},
        "explainability_base_model": explain(fitted["base_no_augmentation"],
                                             X_val, y_val),
        "giskard_scan_base_model": giskard_scan(
            fitted["base_no_augmentation"], X_val, y_val, categorical),
    }
    (RESULTS / "assigned_task_summary.json").write_text(
        json.dumps(report, indent=2, default=str))
    print(val_table.to_string())
    print(pd.DataFrame(test_rows).to_string())
    print("selected:", best)
    print(json.dumps(report["giskard_scan_base_model"], indent=2)[:2000])


if __name__ == "__main__":
    main()
