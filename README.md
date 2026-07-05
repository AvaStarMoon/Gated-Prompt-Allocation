# Gated Prompt Allocation for Exemplar-Free Histopathology Continual Learning

This repository provides the PyTorch implementation of **Gated Prompt Allocation (GPA)**, a data-driven layer-wise prompt allocation method for exemplar-free class-incremental learning (CIL) in colorectal histopathology image classification.

GPA is built upon the DualPrompt PyTorch implementation and extends it by introducing a learnable prompt placement mechanism. Instead of using a fixed prompt attaching configuration, GPA learns gate coefficients to automatically determine where prompts should be injected and how strongly the general prompt (G-Prompt) and selected expert prompt (E-Prompt) should contribute across Transformer layers.

## Overview

This code supports class-incremental learning experiments on colorectal histopathology datasets. In our setting, tissue categories are introduced sequentially, and the model must recognize all learned classes without task identity at inference.

The main changes include:

- implementation of the proposed Gated Prompt Allocation module;
- modification of the Vision Transformer prompt injection mechanism;
- support for colorectal histopathology datasets;
- training and evaluation scripts for exemplar-free CIL experiments;
- computation of continual learning metrics, including average accuracy, forgetting, and the Stability--Plasticity Balance (SPB) score.

## Repository Structure
```text
.
├── configs/
│   ├── cifar100_dualprompt.py      # Configuration for CIFAR-100 DualPrompt experiments
│   ├── crc_dualprompt.py           # Configuration for CRC-HE-VAL-7K histopathology experiments
│   ├── imr_dualprompt.py           # Configuration for ImageNet-R DualPrompt experiments
│   └── nct_dualprompt.py           # Configuration for NCT-CRC-HE-100K histopathology experiments
│
├── continual_datasets/
│   ├── continual_datasets.py       # Continual learning dataset construction utilities
│   └── dataset_utils.py            # Dataset helper functions
│
├── analysis/
│   ├── barplot_SPBscore.py                         # Generates SPB score comparison bar plots
│   ├── f1_score.py                                 # Generates class-wise F1-score comparison plots
│   ├── lambdaAnalysisPlot.py                       # Generates SPB sensitivity analysis under different lambda values
│   ├── PerformanceRetentionPlot.py                 # Generates task-level accuracy/retention dynamics plots
│   ├── CM_and_ROC_Curve.py                         # Generates Confusion Matrix and ROC curves
│   ├── TaskLevelForgettingAnalysis_DualPrompt.py   # Analyzes task-level forgetting for DualPrompt
│   └── TaskLevelForgettingAnalysis_GPA.py          # Analyzes task-level forgetting for GPA
│
├── alpha_values_utils.py           # Logging and plotting utilities for learned GPA gate values
├── attention.py                    # Attention module used by the ViT backbone
├── datasets.py                     # Dataset registration and loading interface
├── engine.py                       # Training and evaluation loops, including GPA loss terms
├── main.py                         # Main entry point for training and evaluation
├── models.py                       # Model construction utilities
├── nct_dataset.py                  # Colorectal histopathology dataset loader
├── prompt.py                       # Prompt-related modules inherited/adapted from DualPrompt
├── utils.py                        # General utility functions
├── vision_transformer.py           # ViT backbone with GPA layer-wise prompt allocation
│
├── run_sequential_GPA_0527.sh      # Example script for sequential GPA-style training
├── vit_Grad_Cam_0602.py            # Grad-CAM visualization script
│
├── requirements.txt                # Python package dependencies
├── README.md                       # README for GPA repository
├── LICENSE                         # Apache-2.0 license
└── NOTICE.txt                      # Attribution and modification notice
```

## Environment
The code was developed and tested with the following environment:

Python 3.8
PyTorch 1.12.1
torchvision 0.13.1
timm 0.6.7
Pillow 9.2.0
matplotlib 3.5.3

##Dataset Preparation

This repository does not redistribute the datasets. Please download the public colorectal histopathology datasets from their official sources https://zenodo.org/records/1214456: 

NCT-CRC-HE-100K
CRC-HE-VAL-7K

After downloading, organize the dataset path as required by nct_datasets.py, and pass the dataset root to --data-path

```text
/path/to/dataset/
├── NCT-CRC-HE-100K/
│   ├── ADI/
│   ├── BACK/
│   ├── DEB/
│   ├── LYM/
│   ├── MUC/
│   ├── MUS/
│   ├── NORM/
│   ├── STR/
│   └── TUM/
└── CRC-HE-VAL-7K/
    ├── ADI/
    ├── BACK/
    ├── DEB/
    ├── LYM/
    ├── MUC/
    ├── MUS/
    ├── NORM/
    ├── STR/
    └── TUM/
```
## Dataset-Level Normalization

For colorectal histopathology experiments, we apply dataset-level normalization
before training and evaluation. The normalization statistics are computed from
the training split of each dataset and then applied consistently to the
corresponding training, validation, and testing images.

This strategy reduces variation caused by dataset-specific color and intensity
distributions in H&E-stained histopathology images and ensures that all methods
are evaluated under the same preprocessing pipeline.

The normalization statistics used in our experiments are:

NCT-CRC-HE-100K:
MEAN = [0.7407602678765357, 0.5331834983258512, 0.7059645662899071]
STD = [0.1645373747807355, 0.21727045770713097, 0.15716628264487972]

CRC-HE-VAL-7K:
MEAN = [0.7269596123113865, 0.5353846986752981, 0.7093665061342523]
STD = [0.1816720444314934, 0.24246543915041732, 0.17711712459546333]

##Task Construction

We construct class-incremental learning scenarios by dividing the nine tissue categories into three sequential tasks:

Task 1: ADI, BACK, DEB
Task 2: LYM, MUC, MUS
Task 3: NORM, STR, TUM

##Training
Example command for training GPA on the colorectal histopathology CIL setting:

python -m torch.distributed.launch \
    --nproc_per_node=1 \
    --use_env main.py \
    nct_gpa \
    --model vit_base_patch16_224 \
    --batch-size 24 \
    --data-path /path/to/dataset/ \
    --output_dir ./output/gpa_nct

Please adjust the experiment name, batch size, data path, and output directory according to your environment.

##Metrics

We report standard continual learning metrics:

Average Accuracy: average evaluation accuracy over learned tasks;
Forgetting: average performance degradation on previously learned tasks;
SPB score: Stability--Plasticity Balance score, which summarizes the trade-off between average accuracy and forgetting.

##Acknowledgement

This repository is built upon the PyTorch implementation of DualPrompt. We thank the authors of DualPrompt and the maintainers of the PyTorch implementation for releasing their code.

##License

This repository is released under the Apache License 2.0. See LICENSE for details.

The original DualPrompt PyTorch implementation is also released under Apache License 2.0. Modified files retain attribution to the original implementation where applicable.

##Citation

If you use this repository, please cite the following works.

@inproceedings{wang2022dualprompt,
  title={DualPrompt: Complementary Prompting for Rehearsal-free Continual Learning},
  author={Wang, Zifeng and Zhang, Zizhao and Ebrahimi, Sayna and Sun, Ruoxi and Zhang, Han and Lee, Chen-Yu and Ren, Xiaoqi and Su, Guolong and Perot, Vincent and Dy, Jennifer and others},
  booktitle={European Conference on Computer Vision},
  year={2022}
}

Citation for GPA is omitted during double-blind review and will be added after publication.
