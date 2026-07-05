

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    auc,
    roc_auc_score
)
from sklearn.preprocessing import label_binarize
import seaborn as sns
import numpy as np
from pathlib import Path


PRED_DIR = (Path("/Users/yuanyuanwu/Documents/2026 Spring/MICCAI 2026/baseline/figures-06052026"))

#test_probs_path = PRED_DIR / "DPA_test_probs.csv"
test_probs_path = PRED_DIR / "dualprompt_test_probs.csv"

if not test_probs_path.is_file():
    raise FileNotFoundError(f"Missing: {test_probs_path}")

df_all = pd.read_csv(test_probs_path)

class_names = ['ADI', 'BACK', 'DEB', 'LYM', 'MUC', 'MUS', 'NORM', 'STR', 'TUM']
n_classes = len(class_names)
labels = list(range(n_classes))
prob_cols = [f"prob_{i}" for i in range(n_classes)]

required_cols = ["y_true", "y_pred"] + prob_cols
missing_cols = [c for c in required_cols if c not in df_all.columns]

if missing_cols:
    raise ValueError(f"Missing required columns in test_probs.csv: {missing_cols}")

df_all["y_true"] = df_all["y_true"].astype(int)
df_all["y_pred"] = df_all["y_pred"].astype(int)

y_true = df_all["y_true"].values
y_pred = df_all["y_pred"].values
y_score = df_all[prob_cols].values

#============================================================
# 1. Confusion Matrix
# ============================================================
cm = confusion_matrix(y_true, y_pred, labels=labels)

row_totals = cm.sum(axis=1)
y_labels = [f"{name} (n={total})" for name, total in zip(class_names, row_totals)]

fig, ax = plt.subplots(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=False,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=y_labels,
    cbar=True,
    ax=ax
)

threshold = cm.max() / 2.0
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        value = cm[i, j]
        color = "white" if value > threshold else "black"
        ax.text(
            j + 0.5,
            i + 0.5,
            f"{value:d}",
            ha="center",
            va="center",
            color=color,
            fontsize=18
        )

ax.set_xlabel("Predicted label", fontsize=20)
ax.set_ylabel("True label", fontsize=20)
ax.set_title("Confusion Matrix After Task 3", fontsize=20, fontweight="bold")

plt.xticks(rotation=45, ha="right", fontsize=20)
plt.yticks(rotation=0, fontsize=20)
plt.tight_layout()

target_dir = Path('/Users/yuanyuanwu/Documents/2026 Spring/MICCAI 2026/baseline/figures-06052026')

plt.savefig(target_dir / "ConfusionMatrix_DualPrompt_nct.png", dpi=500, bbox_inches="tight")
#plt.savefig(target_dir / "ConfusionMatrix_DPA_nct.pdf", bbox_inches="tight")
plt.show()


# ============================================================
# 2. Overall Metrics
# ============================================================
overall_accuracy = accuracy_score(y_true, y_pred)
macro_precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
macro_recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

weighted_precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
weighted_recall = recall_score(y_true, y_pred, average="weighted", zero_division=0)
weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

print("\nOverall metrics:")
print(f"Overall Accuracy:   {overall_accuracy:.4f}")
print(f"Macro Precision:    {macro_precision:.4f}")
print(f"Macro Recall:       {macro_recall:.4f}")
print(f"Macro F1:           {macro_f1:.4f}")
print(f"Weighted Precision: {weighted_precision:.4f}")
print(f"Weighted Recall:    {weighted_recall:.4f}")
print(f"Weighted F1:        {weighted_f1:.4f}")


overall_metrics_df = pd.DataFrame({
    "metric": [
        "overall_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1"
    ],
    "value": [
        overall_accuracy,
        macro_precision,
        macro_recall,
        macro_f1,
        weighted_precision,
        weighted_recall,
        weighted_f1
    ]
})

overall_metrics_df.to_csv(PRED_DIR / "DPA_overall_metrics.csv", index=False)


# ============================================================
# 3. Per-class Metrics
# ============================================================
report = classification_report(
    y_true,
    y_pred,
    labels=labels,
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()
per_class_df = report_df.loc[class_names, ["precision", "recall", "f1-score", "support"]]

# In multiclass classification, per-class accuracy is often equivalent to recall
# when defined as correct samples of this class / total true samples of this class.
per_class_df["per_class_accuracy"] = per_class_df["recall"]

print("\nPer-class metrics:")
print(per_class_df)

per_class_df.to_csv(PRED_DIR / "DPA_per_class_metrics.csv", index=True)


# ============================================================
# 4. Multiclass ROC Curve: One-vs-Rest
# ============================================================
# Binarize ground-truth labels for multiclass ROC
y_true_bin = label_binarize(y_true, classes=labels)

fpr = {}
tpr = {}
roc_auc = {}

for i in range(n_classes):
    fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_score[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

# Micro-average ROC
fpr["micro"], tpr["micro"], _ = roc_curve(y_true_bin.ravel(), y_score.ravel())
roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

# Macro-average AUC
macro_auc = roc_auc_score(
    y_true_bin,
    y_score,
    average="macro",
    multi_class="ovr"
)

weighted_auc = roc_auc_score(
    y_true_bin,
    y_score,
    average="weighted",
    multi_class="ovr"
)

print("\nROC AUC:")
for i, name in enumerate(class_names):
    print(f"{name}: AUC = {roc_auc[i]:.4f}")

print(f"Micro-average AUC:    {roc_auc['micro']:.4f}")
print(f"Macro-average AUC:    {macro_auc:.4f}")
print(f"Weighted-average AUC: {weighted_auc:.4f}")


# Save AUC values
auc_df = pd.DataFrame({
    "class_id": labels,
    "class_name": class_names,
    "auc": [roc_auc[i] for i in labels]
})

summary_auc_df = pd.DataFrame({
    "class_id": ["micro", "macro", "weighted"],
    "class_name": ["micro_average", "macro_average", "weighted_average"],
    "auc": [roc_auc["micro"], macro_auc, weighted_auc]
})

auc_df = pd.concat([auc_df, summary_auc_df], ignore_index=True)
auc_df.to_csv(PRED_DIR / "DPA_roc_auc_values.csv", index=False)


# Plot ROC curves
fig, ax = plt.subplots(figsize=(8, 8))

for i, class_name in enumerate(class_names):
    ax.plot(
        fpr[i],
        tpr[i],
        lw=2,
        label=f"{class_name} (AUC = {roc_auc[i]:.4f})"
    )

ax.plot(
    fpr["micro"],
    tpr["micro"],
    linestyle=":",
    linewidth=3,
    label=f"Micro-average (AUC = {roc_auc['micro']:.4f})"
)

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    lw=2,
    label="Random classifier (AUC = 0.5000)"
)

ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.05])
ax.set_xlabel("False Positive Rate", fontsize=20)
ax.set_ylabel("True Positive Rate", fontsize=20)
ax.set_title("Multiclass ROC Curves After Task 3", fontsize=20, fontweight="bold")
ax.legend(loc="lower right", fontsize=12)

plt.tight_layout()
plt.savefig(target_dir / "ROC_Curve_DualPrompt_nct.png", dpi=500, bbox_inches="tight")
#plt.savefig(target_dir/ "ROC_Curve_DPA_nct.pdf", bbox_inches="tight")
plt.show()
