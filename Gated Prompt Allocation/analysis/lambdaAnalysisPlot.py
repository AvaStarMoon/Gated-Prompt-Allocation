

import matplotlib.pyplot as plt
import numpy as np

# based on Table 4: Stability and Plasticity Balance (SPB) Scores of Continual Learning Methods under Different λ Settings for Histopathology Images.
lambdas = [0.1, 0.2, 1.0, 2.0]
#NCT
l2p_spb = [75.45,72.88,52.38,26.76]
codaprompt_spb=[79.93,79.76,78.38,76.66]
dual_prompt_spb = [85.71, 85.27, 81.65, 77.12]
dpa_spb = [89.25, 88.64, 83.68,77.49]


#CRC
#l2p_spb = [85.33, 85.21,84.22, 82.99]
#codaprompt_spb=[85.18, 84.45,78.58,71.24]
#dual_prompt_spb = [85.37, 85.32, 84.91, 84.39]
#dpa_spb = [86.79, 86.77, 86.61, 86.42]


plt.figure(figsize=(8, 5))


plt.plot(lambdas, l2p_spb, marker='D', linestyle=':', linewidth=3,
         color='#6A00FF', label='L2P')

plt.plot(lambdas, codaprompt_spb, marker='^', linestyle='-.', linewidth=3,
         color='#E69F00', label='CODA-Prompt')

plt.plot(lambdas, dual_prompt_spb, marker='s', linestyle='--', linewidth=3,
         color='#009E73', label='DualPrompt')

plt.plot(lambdas, dpa_spb, marker='o', linestyle='-', linewidth=3,
         color='#D55E00', label='Ours (GPA)')
#  (Intersection)
#plt.annotate('Result Flips ($\lambda > 1.92$)', xy=(1.92, 79.5), xytext=(1.2, 79),
 #            arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=5))


plt.title('SPB Score Sensitivity Analysis', fontsize=16)
plt.xlabel('Forgetting Penalty ($\lambda$)', fontsize=16)
plt.ylabel('Stability-Plasticity Balance', fontsize=16)

plt.xticks(np.arange(0, 2.1, 0.2))

# Remove grid to match the first figure style
plt.grid(False)

#plt.grid(True, linestyle=':', alpha=0.6)
plt.legend()


plt.savefig('/Users/yuanyuanwu/Documents/2026 Spring/MICCAI 2026/baseline/figures-06052026/nct_spb_sensitivity.png', dpi=500)
plt.show()