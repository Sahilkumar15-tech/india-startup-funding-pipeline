import json
import os
import tempfile
import warnings

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mplconfig"))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = r"D:\Startup-growth"
DATA_PATH = os.path.join(ROOT, "data", "processed", "startups_clean.csv")
MODEL_DIR = os.path.join(ROOT, "model")
FIG_DIR = os.path.join(ROOT, "docs", "figures")

TIER_LABELS = ["<1M", "1-10M", "10-100M", ">=100M"]
TIER_TO_INT = {lbl: idx for idx, lbl in enumerate(TIER_LABELS)}

TASK_A_NUM = ["company_age", "founded_year", "year", "quarter", "investor_count"]
TASK_A_CAT = ["sector", "city", "zone", "stage_group", "stage", "lead_investor_group"]
TASK_A_FEATURES = TASK_A_NUM + TASK_A_CAT

TASK_B_STAGE_LABELS = ["Early", "Growth", "Late", "Debt"]
TASK_B_STAGE_TO_INT = {lbl: idx for idx, lbl in enumerate(TASK_B_STAGE_LABELS)}
TASK_B_NUM = ["log_amount", "company_age", "founded_year", "year", "quarter", "investor_count"]
TASK_B_CAT = ["sector", "city", "zone", "lead_investor_group"]
TASK_B_FEATURES = TASK_B_NUM + TASK_B_CAT


def assign_funding_tier(amount_usd: pd.Series) -> pd.Series:
    return pd.cut(
        amount_usd,
        bins=[0, 1_000_000, 10_000_000, 100_000_000, float("inf")],
        labels=TIER_LABELS,
        right=False,
    ).astype(str)


def build_preprocessor(num_cols, cat_cols) -> ColumnTransformer:
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )


def evaluate_predictions(y_true, y_pred, labels) -> dict:
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(labels))),
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels)))).tolist()
    return {
        "accuracy": round(float(acc), 4),
        "balanced_accuracy": round(float(bal_acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "per_class": {
            lbl: {
                "precision": round(float(report[lbl]["precision"]), 4),
                "recall": round(float(report[lbl]["recall"]), 4),
                "f1": round(float(report[lbl]["f1-score"]), 4),
                "support": int(report[lbl]["support"]),
            }
            for lbl in labels
        },
        "confusion_matrix": cm,
    }


def make_candidate_models():
    return {
        "MajorityBaseline": (DummyClassifier(strategy="most_frequent"), False),
        "LogisticRegression": (
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
            False,
        ),
        "RandomForest": (
            RandomForestClassifier(
                n_estimators=300, max_depth=16, min_samples_leaf=3, class_weight="balanced", random_state=42, n_jobs=1
            ),
            False,
        ),
        "GradientBoosting": (
            GradientBoostingClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42),
            True,
        ),
        "XGBoost": (
            XGBClassifier(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                eval_metric="mlogloss",
                n_jobs=1,
            ),
            True,
        ),
        "LightGBM": (
            LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=31,
                class_weight="balanced",
                random_state=42,
                verbose=-1,
                n_jobs=1,
            ),
            False,
        ),
    }


def get_param_grid(model_name: str):
    if model_name == "RandomForest":
        return {
            "clf__n_estimators": [200, 350, 500],
            "clf__max_depth": [10, 14, 18, 24, None],
            "clf__min_samples_leaf": [1, 2, 4, 8],
            "clf__max_features": ["sqrt", "log2", 0.4],
        }
    if model_name == "LightGBM":
        return {
            "clf__n_estimators": [150, 250, 400],
            "clf__learning_rate": [0.03, 0.05, 0.08],
            "clf__num_leaves": [15, 31, 63],
            "clf__min_child_samples": [10, 20, 40],
            "clf__subsample": [0.75, 0.9, 1.0],
            "clf__colsample_bytree": [0.7, 0.85, 1.0],
        }
    if model_name == "XGBoost":
        return {
            "clf__n_estimators": [150, 250, 400],
            "clf__learning_rate": [0.03, 0.05, 0.08],
            "clf__max_depth": [3, 4, 5, 6],
            "clf__min_child_weight": [1, 3, 5],
            "clf__subsample": [0.75, 0.9, 1.0],
            "clf__colsample_bytree": [0.7, 0.85, 1.0],
        }
    if model_name == "GradientBoosting":
        return {
            "clf__n_estimators": [120, 200, 300],
            "clf__learning_rate": [0.03, 0.05, 0.1],
            "clf__max_depth": [3, 4, 5],
            "clf__min_samples_leaf": [2, 5, 10],
        }
    return {
        "clf__C": [0.05, 0.1, 0.5, 1.0, 2.0, 5.0],
    }


def save_confusion_matrix_plot(cm, labels, out_path: str, title: str):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="Actual Tier",
        xlabel="Predicted Tier",
        title=title,
    )
    thresh = np.max(cm) / 2.0
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(
                j,
                i,
                format(cm[i][j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i][j] > thresh else "black",
                fontsize=11,
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_permutation_plot(pipe, X_eval, y_eval, out_path: str):
    perm = permutation_importance(
        pipe,
        X_eval,
        y_eval,
        n_repeats=10,
        random_state=42,
        scoring="f1_macro",
        n_jobs=1,
    )
    order = np.argsort(perm.importances_mean)
    names = np.array(X_eval.columns)[order]
    means = perm.importances_mean[order]
    stds = perm.importances_std[order]

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(names, means, xerr=stds, color="#2563eb", alpha=0.88)
    ax.axvline(0.0, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("Mean Decrease in Macro-F1 when Permuted")
    ax.set_title("Task A: Permutation Feature Importance (Test Set)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return {str(n): round(float(m), 5) for n, m in zip(reversed(names), reversed(means))}


def save_shap_plot(pipe, X_sample, out_path: str):
    pre = pipe.named_steps["prep"]
    clf = pipe.named_steps["clf"]
    X_trans = pre.transform(X_sample)
    feature_names = pre.get_feature_names_out()
    X_df = pd.DataFrame(X_trans, columns=feature_names)

    try:
        explainer = shap.TreeExplainer(clf)
        shap_vals = explainer.shap_values(X_df)
        X_plot = X_df
    except Exception:
        # Multi-class sklearn GradientBoostingClassifier requires model-agnostic Explainer on predict_proba
        X_bg = shap.sample(X_df, min(50, len(X_df)), random_state=42)
        X_plot = X_df.iloc[: min(150, len(X_df))]
        explainer = shap.Explainer(clf.predict_proba, X_bg)
        shap_vals = explainer(X_plot, max_evals=max(2 * X_df.shape[1] + 1, 500)).values

    # For multi-class (list of arrays or 3D array), plot summary across classes
    plt.figure(figsize=(9, 6))
    if isinstance(shap_vals, list):
        shap.summary_plot(shap_vals, X_plot, class_names=TIER_LABELS, max_display=15, show=False)
    elif getattr(shap_vals, "ndim", 2) == 3:
        # shape (n_samples, n_features, n_classes) -> list of (n_samples, n_features)
        class_list = [shap_vals[:, :, k] for k in range(shap_vals.shape[2])]
        shap.summary_plot(class_list, X_plot, class_names=TIER_LABELS, max_display=15, show=False)
    else:
        shap.summary_plot(shap_vals, X_plot, max_display=15, show=False)

    plt.title("Task A: SHAP Feature Impact Summary (Top 15 Encoded Features)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close("all")


def run_task_a(df_valid: pd.DataFrame):
    print("\n================ TASK A: Predict funding_tier (NO amount_usd / log_amount / news_mentions) ================")
    df_a = df_valid.copy()
    df_a["funding_tier"] = assign_funding_tier(df_a["amount_usd"])
    df_a["target"] = df_a["funding_tier"].map(TIER_TO_INT)

    train_df = df_a[df_a["year"] <= 2023].copy()
    val_df = df_a[df_a["year"] == 2024].copy()
    test_df = df_a[df_a["year"] >= 2025].copy()

    print(f"Time split counts -> train (<=2023): {len(train_df)}, val (2024): {len(val_df)}, test (2025-2026): {len(test_df)}")

    X_train, y_train = train_df[TASK_A_FEATURES], train_df["target"].values
    X_val, y_val = val_df[TASK_A_FEATURES], val_df["target"].values
    X_test, y_test = test_df[TASK_A_FEATURES], test_df["target"].values

    sample_weights_train = compute_sample_weight("balanced", y_train)

    val_results = {}
    fitted_pipes = {}
    for name, (clf, needs_sw) in make_candidate_models().items():
        pipe = Pipeline([("prep", build_preprocessor(TASK_A_NUM, TASK_A_CAT)), ("clf", clf)])
        if needs_sw:
            pipe.fit(X_train, y_train, clf__sample_weight=sample_weights_train)
        else:
            pipe.fit(X_train, y_train)
        preds_val = pipe.predict(X_val)
        metrics_val = evaluate_predictions(y_val, preds_val, TIER_LABELS)
        val_results[name] = {
            "accuracy": metrics_val["accuracy"],
            "balanced_accuracy": metrics_val["balanced_accuracy"],
            "macro_f1": metrics_val["macro_f1"],
        }
        fitted_pipes[name] = (pipe, needs_sw)
        print(
            f"[Val 2024] {name:<18} | Acc={metrics_val['accuracy']:.4f} "
            f"| BalAcc={metrics_val['balanced_accuracy']:.4f} | Macro-F1={metrics_val['macro_f1']:.4f}"
        )

    # Pick best non-baseline model by Validation Macro-F1
    candidates = {k: v for k, v in val_results.items() if k != "MajorityBaseline"}
    best_name = max(candidates, key=lambda k: candidates[k]["macro_f1"])
    best_base_pipe, best_needs_sw = fitted_pipes[best_name]
    print(f"\nBest untuned model on Val (2024): {best_name} (Macro-F1={val_results[best_name]['macro_f1']:.4f})")

    # Hyperparameter tuning with GroupKFold on TRAIN ONLY (grouped by company_name)
    gkf = GroupKFold(n_splits=5)
    search_pipe = Pipeline(
        [
            ("prep", build_preprocessor(TASK_A_NUM, TASK_A_CAT)),
            ("clf", make_candidate_models()[best_name][0]),
        ]
    )
    n_search_iter = 8 if best_name == "GradientBoosting" else 16
    search = RandomizedSearchCV(
        estimator=search_pipe,
        param_distributions=get_param_grid(best_name),
        n_iter=min(n_search_iter, int(np.prod([len(v) for v in get_param_grid(best_name).values()]))),
        scoring="f1_macro",
        cv=gkf,
        random_state=42,
        n_jobs=1,
        refit=True,
    )
    fit_kw = {"clf__sample_weight": sample_weights_train} if best_needs_sw else {}
    search.fit(X_train, y_train, groups=train_df["company_name"], **fit_kw)

    tuned_val_preds = search.best_estimator_.predict(X_val)
    tuned_val_metrics = evaluate_predictions(y_val, tuned_val_preds, TIER_LABELS)
    print(
        f"[Val 2024] Tuned {best_name:<12} | Acc={tuned_val_metrics['accuracy']:.4f} "
        f"| BalAcc={tuned_val_metrics['balanced_accuracy']:.4f} | Macro-F1={tuned_val_metrics['macro_f1']:.4f} "
        f"| Best CV Macro-F1={search.best_score_:.4f}"
    )
    print(f"Best params: {search.best_params_}")

    if tuned_val_metrics["macro_f1"] >= val_results[best_name]["macro_f1"]:
        final_pipe = search.best_estimator_
        chosen_label = f"Tuned {best_name}"
    else:
        final_pipe = best_base_pipe
        chosen_label = f"Untuned {best_name}"
    print(f"Selected final Task A model (trained on <=2023 only): {chosen_label}")

    # Evaluate ONCE on untouched test set (2025-2026)
    test_preds = final_pipe.predict(X_test)
    test_metrics = evaluate_predictions(y_test, test_preds, TIER_LABELS)

    baseline_test_preds = fitted_pipes["MajorityBaseline"][0].predict(X_test)
    baseline_test_metrics = evaluate_predictions(y_test, baseline_test_preds, TIER_LABELS)

    # Leakage sanity check
    if test_metrics["accuracy"] > 0.90 or test_metrics["macro_f1"] > 0.90:
        raise RuntimeError(
            f"LEAKAGE ALERT: Task A test score exceeded 0.90 (acc={test_metrics['accuracy']}, f1={test_metrics['macro_f1']})."
        )

    # Also check unseen-company subset of 2025-2026 test set (companies not in <=2024)
    seen_companies = set(train_df["company_name"]).union(set(val_df["company_name"]))
    unseen_mask = ~test_df["company_name"].isin(seen_companies)
    unseen_test_metrics = evaluate_predictions(
        y_test[unseen_mask.values], test_preds[unseen_mask.values], TIER_LABELS
    )

    print("\n--- Task A Untouched Test Set Results (2025-2026, N=454) ---")
    print(
        f"Majority Baseline: Acc={baseline_test_metrics['accuracy']:.4f}, "
        f"BalAcc={baseline_test_metrics['balanced_accuracy']:.4f}, Macro-F1={baseline_test_metrics['macro_f1']:.4f}"
    )
    print(
        f"{chosen_label}: Acc={test_metrics['accuracy']:.4f}, "
        f"BalAcc={test_metrics['balanced_accuracy']:.4f}, Macro-F1={test_metrics['macro_f1']:.4f}"
    )
    print("Per-class Test Metrics:")
    for lbl in TIER_LABELS:
        m = test_metrics["per_class"][lbl]
        print(f"  {lbl:<8} P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} (n={m['support']})")
    print(f"Confusion Matrix {TIER_LABELS}: {test_metrics['confusion_matrix']}")
    print(
        f"Unseen-Companies-Only Test Subset (n={int(unseen_mask.sum())}): "
        f"Acc={unseen_test_metrics['accuracy']:.4f}, Macro-F1={unseen_test_metrics['macro_f1']:.4f}"
    )

    # Company-grouped random split (GroupShuffleSplit on company_name) for comparison
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tr_idx, te_idx = next(gss.split(df_a[TASK_A_FEATURES], df_a["target"], groups=df_a["company_name"]))
    gss_train, gss_test = df_a.iloc[tr_idx], df_a.iloc[te_idx]
    overlap = set(gss_train["company_name"]).intersection(set(gss_test["company_name"]))
    assert len(overlap) == 0, f"GroupShuffleSplit leaked {len(overlap)} companies!"

    gss_pipe = Pipeline(
        [
            ("prep", build_preprocessor(TASK_A_NUM, TASK_A_CAT)),
            ("clf", make_candidate_models()[best_name][0]),
        ]
    )
    if chosen_label.startswith("Tuned"):
        gss_pipe.set_params(**search.best_params_)
    gss_sw = compute_sample_weight("balanced", gss_train["target"].values)
    if best_needs_sw:
        gss_pipe.fit(gss_train[TASK_A_FEATURES], gss_train["target"].values, clf__sample_weight=gss_sw)
    else:
        gss_pipe.fit(gss_train[TASK_A_FEATURES], gss_train["target"].values)
    gss_preds = gss_pipe.predict(gss_test[TASK_A_FEATURES])
    gss_metrics = evaluate_predictions(gss_test["target"].values, gss_preds, TIER_LABELS)
    print(
        f"\nGroupShuffleSplit (0 company overlap, train={len(gss_train)}, test={len(gss_test)}): "
        f"Acc={gss_metrics['accuracy']:.4f}, BalAcc={gss_metrics['balanced_accuracy']:.4f}, Macro-F1={gss_metrics['macro_f1']:.4f}"
    )

    # Save plots
    os.makedirs(FIG_DIR, exist_ok=True)
    save_confusion_matrix_plot(
        test_metrics["confusion_matrix"],
        TIER_LABELS,
        os.path.join(FIG_DIR, "confusion_matrix.png"),
        f"Task A Confusion Matrix ({chosen_label}, Test 2025-2026)",
    )
    perm_imp = save_permutation_plot(
        final_pipe, X_test, y_test, os.path.join(FIG_DIR, "permutation_importance.png")
    )
    save_shap_plot(final_pipe, X_test, os.path.join(FIG_DIR, "shap_summary.png"))

    return final_pipe, {
        "task": "Task A (Main): Predict funding_tier without amount_usd, log_amount, or news_mentions",
        "chosen_model": chosen_label,
        "best_cv_macro_f1_train_groupkfold": round(float(search.best_score_), 4),
        "best_params": {k: (None if v is None else v) for k, v in search.best_params_.items()},
        "splits": {
            "train_years": "<=2023",
            "train_rows": int(len(train_df)),
            "val_years": "2024",
            "val_rows": int(len(val_df)),
            "test_years": "2025-2026",
            "test_rows": int(len(test_df)),
            "test_unseen_companies_rows": int(unseen_mask.sum()),
        },
        "validation_2024_comparison": val_results,
        "tuned_validation_2024": {
            "accuracy": tuned_val_metrics["accuracy"],
            "balanced_accuracy": tuned_val_metrics["balanced_accuracy"],
            "macro_f1": tuned_val_metrics["macro_f1"],
        },
        "test_2025_2026_baseline": baseline_test_metrics,
        "test_2025_2026_model": test_metrics,
        "test_2025_2026_unseen_companies_only": unseen_test_metrics,
        "group_shuffle_split_comparison": {
            "train_rows": int(len(gss_train)),
            "test_rows": int(len(gss_test)),
            "company_overlap": 0,
            "metrics": gss_metrics,
        },
        "permutation_importance_macro_f1": perm_imp,
    }


def run_task_b(df_valid: pd.DataFrame):
    print("\n================ TASK B (Secondary): Predict stage_group WITH log_amount ================")
    df_b = df_valid[df_valid["stage_group"].isin(TASK_B_STAGE_LABELS)].copy()
    df_b["target"] = df_b["stage_group"].map(TASK_B_STAGE_TO_INT)

    train_df = df_b[df_b["year"] <= 2023].copy()
    val_df = df_b[df_b["year"] == 2024].copy()
    test_df = df_b[df_b["year"] >= 2025].copy()

    X_train, y_train = train_df[TASK_B_FEATURES], train_df["target"].values
    X_val, y_val = val_df[TASK_B_FEATURES], val_df["target"].values
    X_test, y_test = test_df[TASK_B_FEATURES], test_df["target"].values

    baseline = Pipeline(
        [("prep", build_preprocessor(TASK_B_NUM, TASK_B_CAT)), ("clf", DummyClassifier(strategy="most_frequent"))]
    )
    baseline.fit(X_train, y_train)
    base_test_metrics = evaluate_predictions(y_test, baseline.predict(X_test), TASK_B_STAGE_LABELS)

    # Compare LR, RF, LightGBM on val_df
    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=14, class_weight="balanced", random_state=42, n_jobs=1
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=250, learning_rate=0.05, class_weight="balanced", random_state=42, verbose=-1, n_jobs=1
        ),
    }
    best_name, best_pipe, best_val_f1 = None, None, -1.0
    for name, clf in candidates.items():
        pipe = Pipeline([("prep", build_preprocessor(TASK_B_NUM, TASK_B_CAT)), ("clf", clf)])
        pipe.fit(X_train, y_train)
        val_m = evaluate_predictions(y_val, pipe.predict(X_val), TASK_B_STAGE_LABELS)
        print(f"[Task B Val 2024] {name:<18} | Acc={val_m['accuracy']:.4f} | Macro-F1={val_m['macro_f1']:.4f}")
        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            best_name = name
            best_pipe = pipe

    test_metrics = evaluate_predictions(y_test, best_pipe.predict(X_test), TASK_B_STAGE_LABELS)
    print(
        f"[Task B Test 2025-2026] Baseline Acc={base_test_metrics['accuracy']:.4f} | "
        f"{best_name}: Acc={test_metrics['accuracy']:.4f}, BalAcc={test_metrics['balanced_accuracy']:.4f}, "
        f"Macro-F1={test_metrics['macro_f1']:.4f}"
    )

    return {
        "task": "Task B (Secondary): Predict stage_group (Early/Growth/Late/Debt) WITH log_amount as input (raw stage and news_mentions excluded)",
        "note": "Excludes stage_group == 'Unknown' and news_mentions; uses log_amount as an explicit input feature.",
        "chosen_model": best_name,
        "splits": {"train_rows": int(len(train_df)), "val_rows": int(len(val_df)), "test_rows": int(len(test_df))},
        "test_2025_2026_baseline": base_test_metrics,
        "test_2025_2026_model": test_metrics,
    }


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    df_valid = df[df["amount_usd"].notna()].copy()
    print(f"Loaded {len(df)} rows; kept {len(df_valid)} rows with non-null amount_usd.")

    task_a_pipe, task_a_metrics = run_task_a(df_valid)
    task_b_metrics = run_task_b(df_valid)

    # Save Task A model & metadata for Flask app
    model_path = os.path.join(MODEL_DIR, "model.joblib")
    joblib.dump(task_a_pipe, model_path)

    feature_meta = {
        "numeric_features": TASK_A_NUM,
        "categorical_features": TASK_A_CAT,
        "target_labels": TIER_LABELS,
        "dropdown_options": {
            "sector": sorted(df_valid["sector"].fillna("Unknown").unique().tolist()),
            "city": sorted(df_valid["city"].fillna("Unknown").unique().tolist()),
            "zone": sorted(df_valid["zone"].fillna("Unknown").unique().tolist()),
            "stage_group": ["Early", "Growth", "Late", "Debt", "Unknown"],
            "stage": sorted(df_valid["stage"].fillna("Undisclosed").unique().tolist()),
            "lead_investor_group": sorted(df_valid["lead_investor_group"].fillna("Other").unique().tolist()),
        },
        "numeric_defaults": {
            col: float(df_valid[col].median()) for col in TASK_A_NUM
        },
        "city_to_zone": (
            df_valid[["city", "zone"]]
            .dropna()
            .drop_duplicates("city")
            .set_index("city")["zone"]
            .to_dict()
        ),
        "stage_to_group": (
            df_valid[["stage", "stage_group"]]
            .dropna()
            .drop_duplicates("stage")
            .set_index("stage")["stage_group"]
            .to_dict()
        ),
    }
    with open(os.path.join(MODEL_DIR, "feature_columns.json"), "w", encoding="utf-8") as f:
        json.dump(feature_meta, f, indent=2)

    all_metrics = {
        "dataset": {
            "total_rows": int(len(df)),
            "disclosed_amount_rows": int(len(df_valid)),
            "undisclosed_amount_rows": int(len(df) - len(df_valid)),
            "source": "Fliar Research Indian Startup Funding Rounds 2015-2026 (36% sample, CC BY-NC 4.0)",
        },
        "task_a": task_a_metrics,
        "task_b": task_b_metrics,
        "limitations": [
            "5,000-row 36% sample of 13,713 rounds (not full universe).",
            "News-derived dataset: media coverage bias toward larger/urban rounds.",
            "Sector labels come from an upstream automated classifier and contain noise.",
            "974 of 5,000 rounds (19.5%) lack disclosed amount_usd and are excluded from supervised training.",
            "2025-2026 test split has 454 disclosed rounds (2026 covers Jan-Jun only), with only 26 mega-rounds (>=100M).",
        ],
    }
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)

    print(f"\nSaved {model_path}, metrics.json, and feature_columns.json to {MODEL_DIR}")
    print(f"Saved plots to {FIG_DIR}")


if __name__ == "__main__":
    main()
