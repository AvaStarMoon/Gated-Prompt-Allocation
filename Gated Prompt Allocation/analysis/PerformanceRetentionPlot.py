
import matplotlib.pyplot as plt
import numpy as np

#take the mean value for raw accuracy matrics for 3 seeds in NCT dataset
"""
      Task 1  Task 2  Task 3  
Task 1  99.9692 98.4317 92.3432 
Task 2    -     87.0408 91.2430 
Task 3    -       -     87.2765 

      Task 1  Task 2  Task 3  
Task 1  99.9692 97.8167 92.8659 
Task 2    -     96.0035 95.5334 
Task 3    -       -     83.9392 
      Task 1  Task 2  Task 3  
Task 1  99.9692 97.8167 84.1021 
Task 2    -     90.4202 95.2101 
Task 3    -       -     83.4029 

"""
#NCT dataset
nct_seed0 = np.array([
    [99.9692,98.4317,92.3432],
    [np.nan, 87.0408,91.2430],
    [np.nan,np.nan,87.2765]
 
    ])

nct_seed1 = np.array([
    [99.9692,97.8167,92.8659],
    [np.nan, 96.0035,95.5334],
    [np.nan, np.nan, 83.9392]
    ])

nct_seed2 = np.array([
    [99.9692,97.8167,84.1021],
    [np.nan,90.4202,95.2101],
    [np.nan,np.nan,87.2765]
    ])
nct_seeds = np.stack([nct_seed0,nct_seed1,nct_seed2],axis=0)
nct_mean_matrix = np.nanmean(nct_seeds, axis=0)
nct_std_matrix  = np.nanstd(nct_seeds,  axis=0)   

#CRC dataset
crc_seed0 = np.array([
[100.0000,100.0000,99.6094],
[np.nan, 89.0351,89.4737],
[np.nan, np.nan, 52.0661] 
   
 ])
crc_seed1 = np.array([
[100.0000,99.6094,99.2188],
[np.nan,  90.3509,91.6667],
[np.nan, np.nan, 57.8512 ]
    ])
crc_seed2 = np.array([
[100.0000,100.0000,98.8281],
[np.nan, 90.7895,92.1053],
[np.nan, np.nan, 60.3306]
    ])
crc_seeds = np.stack([crc_seed0,crc_seed1,crc_seed2],axis=0)
crc_mean_matrix = np.nanmean(crc_seeds, axis=0)
crc_std_matrix  = np.nanstd(crc_seeds,  axis=0)   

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
def plot_retention(ax, mean_matrix, title):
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
                    fontsize=8.5,
                    color=colors[task_i],
                    va='center',
                    fontweight='bold'
                    )
        #reference line at 100%
    ax.axhline(y=100,color="gray",linestyle='--',
                    linewidth=0.8, alpha=0.5, zorder=-1)
    ax.set_title(title, fontsize=11, fontweight='bold',pad=10)
    ax.set_xlabel('Tasks Learned', fontsize=12)
    ax.set_ylabel('Mean Accuracy (%)', fontsize=12)
    ax.set_xticks([1,2,3])
    ax.set_xticklabels(xtick_labels, fontsize=12)
        
    ax.set_xlim(0.7,3.5)
    ax.set_ylim(50, 108)
    ax.yaxis.set_major_formatter(
    plt.FuncFormatter(lambda val, _: f'{val:.0f}%'))
    ax.legend(fontsize=8.5, frameon=False,
              loc='lower left', handlelength=1.5)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', linestyle='--', alpha=0.3)

fig, axes = plt.subplots(1,2, figsize=(13,5))

plot_retention(axes[0], nct_mean_matrix, 'NCT Dataset')
plot_retention(axes[1], crc_mean_matrix, 'CRC Dataset')

fig.suptitle('Performance Retention Across Tasks — Ours (DPA)',
             fontsize=12, fontweight='bold', y=1.02)

plt.tight_layout()
plt.savefig('performance_retention.pdf', dpi=300, bbox_inches='tight')
plt.savefig('performance_retention.png', dpi=300, bbox_inches='tight')
plt.show()
        
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
