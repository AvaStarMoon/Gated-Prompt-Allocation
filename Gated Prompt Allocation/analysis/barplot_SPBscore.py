
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
#Avg Acc and Forg for NCT
methods = ['L2P', 'CODA-Prompt', 'DualPrompt', 'Ours (GPA)']
#NCT
data ={'Avg Acc':[78.01, 80.10, 86.17, 89.88],'Forgetting':[25.62, 1.72, 4.53, 6.20]}

#CRC
#data ={'Avg Acc':[85.46, 85.92, 85.43, 86.81],'Forgetting':[1.24, 7.34, 0.52, 0.20]}


df = pd.DataFrame(data,index=methods)
df['Net Score'] = df['Avg Acc'] - df['Forgetting']
"""
colors={    'L2P': '#4D73B1',
    'CODA-Prompt':   '#4AA35F',
    'DualPrompt':   '#DC7E48',
    'Ours (GPA)':  '#C3BFEE' }
"""
# ── Each method gets its own dark/light color pair (from your reference figure)
colors = {
    'L2P':        ('#4D73B1', '#9DB4DA'),   # blue
    'CODA-Prompt':('#4AA35F', '#A5D1AE'),   # green
    'DualPrompt': ('#7F77DD', '#C3BFEE'),   # purple 
    'Ours (GPA)': ('#DC7E48', '#ECC9AB'),   # orange(to stand out)
}

numofmethods=len(methods)
y=np.arange(numofmethods)

bar_h=0.35
gap=0.05
our_edge='#8B1A1A'

#fig,ax = plt.subplots(figsize=(9,6))
fig, ax = plt.subplots(figsize=(3.45, 2.25))

label_fs = 8
tick_fs = 8
title_fs = 9
bar_h = 0.28
gap = 0.03

for i, method in enumerate(methods):
    acc_v = df.loc[method, 'Avg Acc']
    forg_v = df.loc[method, 'Forgetting']
    net_v = df.loc[method, 'Net Score']
    acc_c, forg_c = colors[method]

    # Accuracy bar
    ax.barh(y[i] + bar_h/2 + gap/2, acc_v,
            height=bar_h, color=acc_c)

    ax.text(acc_v + 0.4, y[i] + bar_h/2 + gap/2,
            f'{acc_v:.2f}', va='center',
            fontsize=label_fs, color="#333")

    # Forgetting bar
    ax.barh(y[i] - bar_h/2 - gap/2, forg_v,
            height=bar_h, color=forg_c, alpha=0.75)

    ax.text(forg_v + 0.4, y[i] - bar_h/2 - gap/2,
            f'{forg_v:.2f}', va='center',
            fontsize=label_fs, color="#333")

    # SPB score vertical line
    ax.vlines(x=net_v,
              ymin=y[i] - bar_h - gap/2,
              ymax=y[i] + bar_h + gap/2,
              color='#222222',
              linewidth=1.0,
              linestyle='--',
              zorder=5)

    ax.text(net_v + 0.4, y[i] + bar_h + 0.02,
            f'{net_v:.2f}',
            va='bottom',
            fontsize=label_fs,
            color='#222222',
            fontweight='bold')

ax.set_yticks(y)
ax.set_yticklabels(df.index, fontsize=tick_fs)
ax.set_xlabel('(%)', fontsize=tick_fs)
ax.set_title('NCT-CRC-HE-100K', fontsize=title_fs,
             fontweight='bold', style='italic', pad=3)
#ax.set_title('CRC-VAL-HE-7K', fontsize=title_fs,
 #            fontweight='bold', style='italic', pad=3)

ax.tick_params(axis='x', labelsize=tick_fs, length=2)
ax.tick_params(axis='y', length=2)

ax.spines[['top', 'right']].set_visible(False)
ax.axvline(x=0, color='#333', linewidth=0.8)
ax.set_xlim(0, 105)

# Remove legend for single-column figure
# Explain the meaning in the caption instead.

plt.tight_layout(pad=0.3)
plt.savefig('/Users/yuanyuanwu/Documents/2026 Spring/MICCAI 2026/baseline/figures-06052026/'
            'nct_barplot_netsocre.png', dpi=500, bbox_inches='tight')

#plt.savefig('/Users/yuanyuanwu/Documents/2026 Spring/MICCAI 2026/baseline/figures-06052026/'
 #           'crc_barplot_netsocre.png', dpi=500, bbox_inches='tight')
plt.show()
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    