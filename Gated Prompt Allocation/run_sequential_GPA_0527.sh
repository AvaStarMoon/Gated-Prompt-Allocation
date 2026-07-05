#!/bin/bash

datasets=("nct_dualprompt")


TAG="engine_autosearch_sequential_bs64_epoch5_lr0.03_4GPU_L1norm_0622_nct_mean_prompt100_8"
LOG_ROOT="./sequential_0525/logs_${datasets}_${TAG}"
mkdir -p "$LOG_ROOT"


for dataset in "${datasets[@]}"; do
    if [ "$dataset" = "nct_dualprompt" ]; then
        data_path="/path/to/NCT-CRC-HE-100K-split"

    else
        echo "Error: Unknown dataset $dataset"
        exit 1
    fi

    cd /home/wu3yy/YYW/dualprompt-pytorch-autosearch

    #for s in 0 1 2; do
    for s in 0 1 2; do
        PORT=$((29700 + s))
        export MASTER_PORT=$PORT
        export TORCHELASTIC_ERROR_FILE="/tmp/elastic_error_${dataset}_seed_${s}.log"
        export TORCHELASTIC_ENABLE_FILE_TIMESTAMP=1

        echo "Running $dataset seed $s on GPU 1 (MASTER_PORT=$MASTER_PORT)"

        CUDA_VISIBLE_DEVICES=2,3,6,7 python -m torch.distributed.launch \
            --nproc_per_node=4 \
            --master_port=$PORT \
            --use_env main.py "${dataset}" \
            --model vit_base_patch16_224 \
            --batch-size 64 \
            --lr 0.03 \
            --epochs 5 \
            --size 100 \
            --length 8 \
            --top_k 1 \
            --prompt_pool True \
            --use_prompt_mask True \
            --seed "${s}" \
            --data-path "${data_path}" \
            --num_workers 0 \
            --output_dir "./sequential_0525/output_${dataset}_${TAG}_${s}" \
            2>&1 | tee "${LOG_ROOT}/${dataset}_seed_${s}.log"
    done
done
