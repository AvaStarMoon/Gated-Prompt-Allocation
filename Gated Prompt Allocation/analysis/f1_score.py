

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd

# Replace with your real class names
classes = [
    "ADI", "BACK", "DEB", "LYM", "MUC",
    "MUS", "NORM", "STR", "TUM"
]

metrics = ["Precision", "Recall", "F1-score"]

Par_dir = (Path("/Users/yuanyuanwu/Documents/2026 Spring/MICCAI 2026/baseline/figures-06052026"))
# Shape: 9 classes x 3 metrics

dualprompt_class_path = Par_dir / "dualprompt_per_class_metrics.csv"
DPA_class_path = Par_dir / "DPA_per_class_metrics.csv"

if not dualprompt_class_path.is_file():
    raise FileNotFoundError(f"Missing: {dualprompt_class_path}")
if not DPA_class_path .is_file():
    raise FileNotFoundError(f"Missing: {DPA_class_path }")

dualprompt= pd.read_csv(dualprompt_class_path)
DPA= pd.read_csv(DPA_class_path)

print("DualPrompt columns:", dualprompt.columns.tolist())
print("DPA columns:", DPA.columns.tolist())
print(dualprompt.head())
print(DPA.head())

dualprompt = dualprompt.iloc[:,:4].copy()
DPA = DPA.iloc[:,:4].copy()

new_cols = ["Class_name","Precision","Recall","F1-score"]

dualprompt.columns = new_cols
DPA.columns = new_cols

classes = dualprompt["Class_name"].astype(str).tolist()

#convert them to numerical values for the further difference computation
#metric_cols = ["Precision","Recall", "F1-score"]
metric_col="F1-score"

dual_f1 = dualprompt[metric_col].to_numpy()
dpa_f1 = DPA[metric_col].to_numpy()

# Convert to percentage scale if values are in 0-1 range
if max(np.nanmax(np.abs(dual_f1)), np.nanmax(np.abs(dpa_f1))) <= 1:
    dual_f1 = dual_f1 * 100
    dpa_f1 = dpa_f1 * 100
    
x = np.arange(len(classes))

width = 0.36

fig, ax = plt.subplots(figsize=(10, 4.8))

bars1 = ax.bar(x-width/2, dual_f1, width, label = "DualPrompt",color="#2C7FB8" ,
    linewidth=0.6)
bars2 = ax.bar(x+width/2, dpa_f1, width, label = "Ours (GPA)", color="#D95F0E",
    linewidth=0.6)

ax.set_ylabel("F1-score (%)",fontsize=16)
ax.set_xlabel("Class",fontsize=16)
ax.set_xticks(x)
ax.set_xticklabels(classes, rotation=25, ha="right",fontsize=16)
ax.tick_params(axis='y', labelsize=14)

# give more top space
ymax = max(np.nanmax(dual_f1), np.nanmax(dpa_f1))
ax.set_ylim(70, 103)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# legend outside, top center
ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, 1.18),
    ncol=2,
    frameon=False,
    fontsize=16
)

"""
for bars in [bars1, bars2]:
    for bar in bars:
        h = bar.get_height()
        ax.annotate(
            f"{h:.2f}",
            xy=(bar.get_x()+bar.get_width()/2,h),
            xytext = (0,3),
            textcoords = "offset points",
            ha="center",
            va="bottom",
            fontsize=8
            )
     """   
for bars, x_shift, y_shift in [
    (bars1, -5, 4),
    (bars2,  5, 4)
]:
    for bar in bars:
        h = bar.get_height()

        ax.annotate(
            f"{h:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(x_shift, y_shift),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold"
        )
plt.tight_layout()

plt.savefig(Par_dir/"class_level_f1_dualprompt_vs_gpa.png", dpi=500,bbox_inches="tight")
    

"""
delta = DPA_numeric - dualprompt_numeric


fig, ax = plt.subplots(figsize=(6.6, 5.0))

vmax = np.max(np.abs(delta))
im = ax.imshow(delta, aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)

ax.set_xticks(np.arange(len(metrics)))
ax.set_xticklabels(metrics)

ax.set_yticks(np.arange(len(classes)))
ax.set_yticklabels(classes)

ax.set_xlabel("Metric")
ax.set_ylabel("Class")

cbar = plt.colorbar(im, ax=ax)
cbar.set_label(r"$\Delta$ score: DPA - DualPrompt (%)")

for i in range(delta.shape[0]):
    for j in range(delta.shape[1]):
        ax.text(
            j,
            i,
            f"{delta[i, j]:+.2f}",
            ha="center",
            va="center",
            fontsize=8
        )

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
plt.savefig("class_level_delta_metrics_heatmap.png", dpi=600, bbox_inches="tight")
plt.savefig("class_level_delta_metrics_heatmap.pdf", bbox_inches="tight")
plt.show()
"""