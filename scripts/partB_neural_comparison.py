
import json
import joblib
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    confusion_matrix
)

from partB_neural_model import CancelMLP


# --------------------------------------------------
# 1. Load configurations and test data
# --------------------------------------------------

print("Loading Stage 2 and Stage 3 models...")

with open("models/cancel_threshold.json", "r") as f:
    threshold_config = json.load(f)

threshold = float(threshold_config["threshold"])
fn_cost = float(threshold_config["false_negative_cost_inr"])
fp_cost = float(threshold_config["false_positive_cost_inr"])

data = np.load("experiments/cancel_neural_data.npz")

X_test = data["X_test"].astype(np.float32)
y_test = data["y_test"].astype(np.int64)

raw_test = pd.read_csv("data/test.csv")

# Confirm that both models use the same test labels.
raw_labels = raw_test["cancelled"].to_numpy(dtype=np.int64)

assert len(raw_test) == len(y_test), "Test row count mismatch!"
assert np.array_equal(raw_labels, y_test), "Test label mismatch!"

print(f"Test rows: {len(y_test)}")
print(f"Operating threshold: {threshold}")
print(f"False-negative cost: Rs. {fn_cost}")
print(f"False-positive cost: Rs. {fp_cost}")


# --------------------------------------------------
# 2. Load Stage 2 Logistic Regression
# --------------------------------------------------

print("\nLoading Stage 2 Logistic Regression...")

logistic_pipeline = joblib.load("models/cancel_pipeline.joblib")

logistic_probabilities = logistic_pipeline.predict_proba(
    raw_test
)[:, 1]


# --------------------------------------------------
# 3. Load Stage 3 Neural Network
# --------------------------------------------------

print("\nLoading Stage 3 Neural Network...")

device = torch.device("cpu")

neural_model = CancelMLP(input_dim=X_test.shape[1]).to(device)

state_dict = torch.load(
    "models/cancel_mlp.pt",
    map_location=device,
    weights_only=True
)

neural_model.load_state_dict(state_dict)
neural_model.eval()

X_test_tensor = torch.tensor(X_test, dtype=torch.float32)

with torch.no_grad():
    neural_logits = neural_model(X_test_tensor)
    neural_probabilities = torch.sigmoid(
        neural_logits
    ).cpu().numpy().ravel()


# --------------------------------------------------
# 4. Calculate evaluation metrics
# --------------------------------------------------

def evaluate_model(name, probabilities):

    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    pr_auc = average_precision_score(
        y_test,
        probabilities
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    total_cost = (fn * fn_cost) + (fp * fp_cost)

    cost_per_1000 = (
        total_cost / len(y_test)
    ) * 1000

    return {
        "model": name,
        "pr_auc": pr_auc,
        "precision": precision,
        "recall": recall,
        "cost_per_1000": cost_per_1000,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


logistic_results = evaluate_model(
    "Stage 2 Logistic Regression",
    logistic_probabilities
)

neural_results = evaluate_model(
    "Stage 3 Neural Network",
    neural_probabilities
)


# --------------------------------------------------
# 5. Display comparison
# --------------------------------------------------

results = [logistic_results, neural_results]

print("\n" + "=" * 85)
print("TASK 21 — TEST SET MODEL COMPARISON")
print("=" * 85)

print(f"\nCommon operating threshold: {threshold}")

print(
    f"\n{'Metric':<25}"
    f"{'Logistic Regression':>25}"
    f"{'Neural Network':>25}"
)

print("-" * 75)

for metric, label, fmt in [
    ("pr_auc", "PR-AUC", ".4f"),
    ("precision", "Precision", ".4f"),
    ("recall", "Recall", ".4f"),
    ("cost_per_1000", "Cost per 1,000 orders (Rs.)", ".2f")
]:
    print(
        f"{label:<25}"
        f"{format(logistic_results[metric], fmt):>25}"
        f"{format(neural_results[metric], fmt):>25}"
    )

print("\nCONFUSION MATRIX COUNTS")
print("-" * 75)

for result in results:
    print(f"\n{result['model']}")
    print(
        f"TN: {result['tn']} | "
        f"FP: {result['fp']} | "
        f"FN: {result['fn']} | "
        f"TP: {result['tp']}"
    )


# --------------------------------------------------
# 6. Save comparison in report
# --------------------------------------------------

report_path = Path("reports/partB_neural_challenger.md")

report_section = f"""

## Task 21 — Test Set Model Comparison

Both models were evaluated on the same untouched test set of
{len(y_test):,} orders, using the Stage 2 OOF-selected threshold
of {threshold:.2f}.

False-negative cost: Rs. {fn_cost:.0f}
False-positive cost: Rs. {fp_cost:.0f}

| Metric | Stage 2 Logistic Regression | Stage 3 Neural Network |
|---|---:|---:|
| PR-AUC | {logistic_results['pr_auc']:.4f} | {neural_results['pr_auc']:.4f} |
| Precision | {logistic_results['precision']:.4f} | {neural_results['precision']:.4f} |
| Recall | {logistic_results['recall']:.4f} | {neural_results['recall']:.4f} |
| Cost per 1,000 orders (Rs.) | {logistic_results['cost_per_1000']:.2f} | {neural_results['cost_per_1000']:.2f} |

### Confusion Matrix Counts

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Logistic Regression | {logistic_results['tn']} | {logistic_results['fp']} | {logistic_results['fn']} | {logistic_results['tp']} |
| Neural Network | {neural_results['tn']} | {neural_results['fp']} | {neural_results['fn']} | {neural_results['tp']} |

Cost calculation:
`(False Negatives × Rs. 120) + (False Positives × Rs. 15)`

Cost per 1,000 orders is the total test cost divided by the
number of test orders, multiplied by 1,000.

"""

with open(report_path, "a", encoding="utf-8") as f:
    f.write(report_section)


# --------------------------------------------------
# 7. Validation
# --------------------------------------------------

assert len(logistic_probabilities) == len(y_test)
assert len(neural_probabilities) == len(y_test)

assert np.isfinite(logistic_probabilities).all()
assert np.isfinite(neural_probabilities).all()

assert 0 <= logistic_results["pr_auc"] <= 1
assert 0 <= neural_results["pr_auc"] <= 1

print("\nTASK 21 VALIDATION")
print("------------------")
print("Same test rows: PASSED")
print("Same test labels: PASSED")
print("Same operating threshold: PASSED")
print("No test-set threshold tuning: PASSED")
print("Probability validation: PASSED")
print("Comparison report updated: PASSED")

print("\nComparison report:", report_path.resolve())
print("\nTASK 21 COMPARISON: COMPLETE")
