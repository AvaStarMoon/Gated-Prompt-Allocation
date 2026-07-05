
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import re

#take the mean value for raw accuracy matrics for 3 seeds in NCT dataset
"""
Dualprompt - seed_1
 Accuracy Matrix (rows=task evaluated, cols=task trained):
        Task 1    Task 2    Task 3  
Task 1  100.0000  96.0025   90.9902
Task 2     -      89.1566   94.4755
Task 3     -         -      77.7414
Ours (DPA) - seed_1
      Task 1  Task 2  Task 3  
Task 1  99.9692 96.6482 89.3911 
Task 2    -     88.7452 96.6500 
Task 3    -       -     83.7902 

        Task 1     Task 2    Task 3  
Task 1  100.0000   97.6322   89.0836 
Task 2    -        97.5610   97.5610 
Task 3    -       -          84.6841 


"""
#nct_folder_path=Path('/Users/yuanyuanwu/Documents/2026 Spring/MICCAI 2026/baseline/'
               #  'DPA_L1_0603/logs_nct_dualprompt_autosearch_sequential_bs64_epoch5_lr0.03_4GPU_L1norm_0602_nct_mean')
                 #'/DualPrompt_0603/logs_nct_sequential_4GPU_lr0.03_bs64_epochs5_0603')
#crc_folder_path=Path('/Users/yuanyuanwu/Documents/2026 Spring/MICCAI 2026/baseline/'
  #               'DPA_L1_0603/logs_nct_dualprompt_autosearch_sequential_bs64_epoch5_lr0.03_4GPU_L1norm_0602_crc_mean_engine_smallLr_autosearch_0215')

nct_folder_path = Path('/Users/yuanyuanwu/Documents/2026 Spring/MICCAI 2026/baseline/DualPrompt_0603/logs_nct_sequential_4GPU_lr0.03_bs64_epochs5_0603')
crc_folder_path = Path('/Users/yuanyuanwu/Documents/2026 Spring/MICCAI 2026/baseline/DualPrompt_0603/logs_original_nct_sequential_4GPU_lr0.03_bs64_epochs5_0602_crc')
def extract_task_matrix(log_text):
    # Find either "FINAL ACCURACY MATRIX" or "Accuracy Matrix"
    pattern = re.compile(
        r"(FINAL\s+ACCURACY\s+MATRIX|Accuracy\s+Matrix).*?"
        r"Task\s+1\s+Task\s+2\s+Task\s+3\s*"
        r"(.*?)(?:Final\s+Average\s+Accuracy|$)",
        re.DOTALL | re.IGNORECASE
    )

    
    match = pattern.search(log_text)
    
    if match is None:
        return None
    
    matrix_block = match.group(2).strip()#group 1 is Accuracy Matrix
    print("MATRIX BLOCK:")
    print(matrix_block[:500])
    rows=[]
    
    for line in matrix_block.splitlines():
        line = line.strip()
        
        row_match = re.match(r"^Task\s+\d+\s+(.*)$", line)
        if row_match is None:
            continue
        # Remove row label, e.g., "Task 1"
        # Extract numbers even if they are stuck together:
        # e.g., 99.969296.586793.3272 -> 99.9692, 96.5867, 93.3272
        values_part = re.sub(r"^Task\s+\d+\s+", "", line)
        items = re.findall(r"-|\d{1,3}\.\d{4}", values_part)
        
        values = []
        for item in items:
            if item == "-":
                values.append(np.nan)
            else:
                values.append(float(item))
        
        rows.append(values)
        # DualPrompt has no "Final Average Accuracy", so stop after 3 rows
        if len(rows) == 3:
            break
        
    return np.array(rows,dtype=float)

nct_all_results = {}

for log_file in sorted(nct_folder_path.glob("*.log")):
    print(log_file.name)
    text = log_file.read_text(errors="ignore")

    matrix = extract_task_matrix(text)

    if matrix is None:
        print("something is wrong: ", log_file.name)
        continue

    file_key = log_file.stem
    nct_all_results[file_key] = matrix

    print(f"\n{file_key} = np.array([")
    for row in matrix:
        row_str = ", ".join(
            "np.nan" if np.isnan(x) else f"{x:.4f}"
            for x in row
        )
        print(f"    [{row_str}],")
    print("])")
nct_all_matrices = np.stack(list(nct_all_results.values()), axis=0)
nct_mean = np.nanmean(nct_all_matrices,axis=0)

crc_all_results = {}

for log_file in sorted(crc_folder_path.glob("*.log")):
    print(log_file.name)
    text = log_file.read_text(errors="ignore")

    matrix = extract_task_matrix(text)

    if matrix is None:
        print("something is wrong: ", log_file.name)
        continue

    file_key = log_file.stem
    crc_all_results[file_key] = matrix

    print(f"\n{file_key} = np.array([")
    for row in matrix:
        row_str = ", ".join(
            "np.nan" if np.isnan(x) else f"{x:.4f}"
            for x in row
        )
        print(f"    [{row_str}],")
    print("])")
    
crc_all_matrices = np.stack(list(crc_all_results.values()), axis=0)
crc_mean = np.nanmean(crc_all_matrices,axis=0)
#NCT dataset

#compute
#use accuracy
#plot settings
num_tasks = 3
x = np.array([1,2,3])
colors = ['#4D73B1', '#4AA35F', '#DC7E48']
markers     = ['o',       's',       '^'      ]
task_names  = ['Task 1 (ADI,BACK,DEB)',
               'Task 2 (LYM,MUC,MUS)',
               'Task 3 (NORM,STR,TUM)']
xtick_labels = ['Task 1', 'Task 2', 'Task 3']

#use accuracy
def plot_retention(ax, mean_matrix, title=None):
    for task_i in range(num_tasks):
        valid_x = x[task_i:]
        per_mean = mean_matrix[task_i,task_i:]#extract each row's values in mean_matrix
        
        ax.plot(valid_x, per_mean,
                marker=markers[task_i],
                linewidth=2,
                markersize=8,
                color=colors[task_i],
                label=task_names[task_i],
                zorder=3)
        
        #annotate last point with value
        ax.annotate(f'{per_mean[-1]:.2f}%',
                    xy=(valid_x[-1], per_mean[-1]),#last element
                    xytext=(6,0),
                    textcoords='offset points',
                    fontsize=18,
                    color=colors[task_i],
                    va='center',
                    fontweight='bold'
                    )
        #reference line at 100%
    ax.axhline(y=100,color="gray",linestyle='--',
                    linewidth=0.8, alpha=0.5, zorder=-1)
    if title: 
        ax.set_title(title, fontsize=18, fontweight='bold',pad=10)
    ax.set_xlabel('Tasks Learned', fontsize=18)
    ax.set_ylabel('Mean Accuracy (%)', fontsize=18)
    ax.set_xticks([1,2,3])
    ax.set_xticklabels(xtick_labels, fontsize=18)
        
    ax.set_xlim(0.7,3.5)
    ax.set_ylim(50, 108)
    ax.yaxis.set_major_formatter(
    plt.FuncFormatter(lambda val, _: f'{val:.0f}%'))
    ax.legend(fontsize=14, frameon=False,
              loc='lower left', handlelength=1.5)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', linestyle='--', alpha=0.3)
    
"""
fig, axes = plt.subplots(1,2, figsize=(13,5))

plot_retention(axes[0], nct_mean, 'NCT-CRC-HE-100K')
plot_retention(axes[1], crc_mean, 'CRC-VAL-HE-7K')

fig.suptitle('Performance Retention Across Tasks — Ours (DPA)',
             fontsize=12, fontweight='bold', y=1.02)

plt.tight_layout()
target_dir=Path('/Users/yuanyuanwu/Documents/2026 Spring/MICCAI 2026/baseline/'
                'figures-06052026')
#plt.savefig(target_dir/'Task_level_performance_analysis.pdf', dpi=300, bbox_inches='tight')
plt.savefig(target_dir/'Task_level_performance_analysis_DualPrompt.png', dpi=1000, bbox_inches='tight')
plt.show()
"""       

fig, axes = plt.subplots(1,1, figsize=(6.5,5))
#plot_retention(axes, nct_mean, 'NCT-CRC-HE-100K')

#plot_retention(axes, nct_mean)
plot_retention(axes, nct_all_results["nct_dualprompt_seed_0"])

#fig.suptitle('Task-Level Accuracy Dynamics',
 #            fontsize=12, fontweight='bold', y=1.02)
axes.set_title(
    'Task-Level Accuracy Dynamics',
    fontsize=18,
    fontweight='bold',
    pad=6
)

plt.tight_layout()
target_dir=Path('/Users/yuanyuanwu/Documents/2026 Spring/MICCAI 2026/baseline/'
                'figures-06052026')
#plt.savefig(target_dir/'Task_level_performance_analysis.pdf', dpi=300, bbox_inches='tight')
plt.savefig(target_dir/'Task_level_performance_analysis_DualPrompt_seed0.png', dpi=500, bbox_inches='tight')
plt.show()
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
