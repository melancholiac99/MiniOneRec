#!/bin/bash
export NCCL_IB_DISABLE=1        
export WANDB_MODE=disabled      # 强行关闭 wandb，防止卡死

# 自动抓取你刚才生成的真实路径文件
TRAIN_FILE=$(ls ./data/Amazon18/All_Beauty/train/*.csv | head -n 1)
EVAL_FILE=$(ls ./data/Amazon18/All_Beauty/valid/*.csv | head -n 1)
SID_INDEX=$(find . -name "*.index.json" | grep All_Beauty | head -n 1)
ITEM_META=$(find . -name "*.item.json" | grep All_Beauty | head -n 1)

# 强制单卡 VGPU-32G 运行，启用防爆显存的 micro_batch_size=4
torchrun --nproc_per_node 1 \
        sft.py \
        --base_model /root/autodl-tmp/MiniOneRec/Qwen2.5-1.5B-Instruct \
        --batch_size 16 \
        --micro_batch_size 4 \
        --train_file $TRAIN_FILE \
        --eval_file $EVAL_FILE \
        --output_dir ./output/All_Beauty_SFT \
        --category All_Beauty \
        --train_from_scratch False \
        --seed 42 \
        --sid_index_path $SID_INDEX \
        --item_meta_path $ITEM_META \
        --freeze_LLM False