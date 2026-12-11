
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import average_precision_score

from src.features import (
    build_features,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)


ROOT = Path(__file__).resolve().parents[1]
RANDOM_STATE = 42


def main():
    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")

    target = "cancelled"

    excluded = [
        target,
        "refund_issued",
        "delivery_time_min",
    ]

    y_train = train[target].astype(int)
    y_test = test[target].astype(int)

    # Calculate restaurant frequency from training data only.
    freq_counts = train["restaurant_id"].value_counts()

    X_train_raw = train.drop(columns=excluded)
    X_test_raw = test.drop(columns=excluded)

    X_train_features = build_features(X_train_raw, freq_counts)
    X_test_features = build_features(X_test_raw, freq_counts)

    numeric_features = NUMERIC_FEATURES + [
        "prep_time_min",
        "rider_load",
    ]

    categorical_features = CATEGORICAL_FEATURES

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                drop="first",
                            ),
                        ),
                    ]
                ),
                categorical_features,
            ),
        ]
    )

    X_train = preprocessor.fit_transform(X_train_features)
    X_test = preprocessor.transform(X_test_features)

    feature_names = preprocessor.get_feature_names_out()

    # ---------------------------------------------------------
    # 1. Unrestricted decision tree
    # ---------------------------------------------------------
    full_tree = DecisionTreeClassifier(
        criterion="gini",
        random_state=RANDOM_STATE,
    )

    full_tree.fit(X_train, y_train)

    full_train_probs = full_tree.predict_proba(X_train)[:, 1]
    full_test_probs = full_tree.predict_proba(X_test)[:, 1]

    full_train_pr_auc = average_precision_score(
        y_train, full_train_probs
    )
    full_test_pr_auc = average_precision_score(
        y_test, full_test_probs
    )

    # ---------------------------------------------------------
    # 2. Pruned decision tree
    # ---------------------------------------------------------
    pruned_tree = DecisionTreeClassifier(
        criterion="gini",
        max_depth=5,
        min_samples_leaf=30,
        random_state=RANDOM_STATE,
    )

    pruned_tree.fit(X_train, y_train)

    pruned_train_probs = pruned_tree.predict_proba(X_train)[:, 1]
    pruned_test_probs = pruned_tree.predict_proba(X_test)[:, 1]

    pruned_train_pr_auc = average_precision_score(
        y_train, pruned_train_probs
    )
    pruned_test_pr_auc = average_precision_score(
        y_test, pruned_test_probs
    )

    # ---------------------------------------------------------
    # 3. Manual root Gini calculation and library verification
    # ---------------------------------------------------------
    class_counts = np.bincount(y_train, minlength=2)
    class_proportions = class_counts / class_counts.sum()

    manual_root_gini = 1 - np.sum(class_proportions ** 2)
    library_root_gini = full_tree.tree_.impurity[0]

    assert abs(manual_root_gini - library_root_gini) < 1e-9, (
        f"Gini mismatch: manual={manual_root_gini}, "
        f"library={library_root_gini}"
    )

    print("\nROOT GINI VERIFICATION")
    print("----------------------")
    print(f"Class counts: {class_counts.tolist()}")
    print(f"Manual root Gini: {manual_root_gini:.12f}")
    print(f"Library root Gini: {library_root_gini:.12f}")
    print("Gini assertion: PASSED")

    # ---------------------------------------------------------
    # 4. Results and generalisation gaps
    # ---------------------------------------------------------
    results = pd.DataFrame(
        [
            {
                "model": "Unrestricted Decision Tree",
                "train_pr_auc": full_train_pr_auc,
                "test_pr_auc": full_test_pr_auc,
                "train_test_gap": full_train_pr_auc - full_test_pr_auc,
                "max_depth": full_tree.get_depth(),
                "leaf_nodes": full_tree.get_n_leaves(),
            },
            {
                "model": "Pruned Decision Tree",
                "train_pr_auc": pruned_train_pr_auc,
                "test_pr_auc": pruned_test_pr_auc,
                "train_test_gap": (
                    pruned_train_pr_auc - pruned_test_pr_auc
                ),
                "max_depth": pruned_tree.get_depth(),
                "leaf_nodes": pruned_tree.get_n_leaves(),
            },
        ]
    )

    results_dir = ROOT / "experiments"
    results_dir.mkdir(exist_ok=True)

    results.to_csv(
        results_dir / "cancel_tree_results.csv",
        index=False,
    )

    print("\nDECISION TREE COMPARISON")
    print("------------------------")
    print(results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # ---------------------------------------------------------
    # 5. Print pruned tree rules (maximum depth 4)
    # ---------------------------------------------------------
    rules = export_text(
        pruned_tree,
        feature_names=list(feature_names),
        max_depth=4,
    )

    report_dir = ROOT / "reports"
    report_dir.mkdir(exist_ok=True)

    rules_path = report_dir / "partB_cancel_tree_rules.txt"
    rules_path.write_text(rules, encoding="utf-8")

    print("\nPRUNED TREE RULES (MAXIMUM DISPLAY DEPTH 4)")
    print("-------------------------------------------")
    print(rules)

    print("\nSaved:")
    print("experiments/cancel_tree_results.csv")
    print("reports/partB_cancel_tree_rules.txt")


if __name__ == "__main__":
    main()
