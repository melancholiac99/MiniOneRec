#!/bin/bash

export NCCL_IB_DISABLE=1        # 禁用 IB，适配你的 v-GPU 网络
export TORCH_LOAD_SAFELY_OVERRIDE=1
# 1. 强制改成你正在跑的 All_Beauty 数据集
for category in "All_Beauty"; do
    # 2. 动态抓取文件路径（请根据你的实际文件夹结构检查确认）
    # 如果找不到，直接把这里改成绝对路径，比如 train_file="./Amazon18/All_Beauty/All_Beauty.train.csv"
    train_file=$(ls ./data/Amazon18/All_Beauty/train/*.csv | head -n 1)
    eval_file=$(ls ./data/Amazon18/All_Beauty/valid/*.csv | head -n 1)
    
    # 注意：这里的 info_file 需要是包含 item 映射的 txt 或对应文件
    info_file=$(ls ./data/Amazon18/All_Beauty/info/*.txt | head -n 1) 

    SID_INDEX=$(find . -name "*.index.json" | grep All_Beauty | head -n 1)
    ITEM_META=$(find . -name "*.item.json" | grep All_Beauty | head -n 1)

    # 3. 核心改动：--num_processes 设为 2，榨干双卡
    HF_ENDPOINT=https://hf-mirror.com accelerate launch \
        --config_file ./config/zero2_opt.yaml \
        --num_processes 2 \
        --main_process_port 29503 \
        rl.py \
        --model_path ./output/All_Beauty_SFT \
        --train_batch_size 16 \
        --eval_batch_size 32 \
        --num_train_epochs 2 \
        --gradient_accumulation_steps 4 \
        --train_file ${train_file} \
        --eval_file ${eval_file} \
        --info_file ${info_file} \
        --category ${category} \
        --sample_train False \
        --eval_step 0.05 \
        --reward_type ranking \
        --num_generations 16 \
        --mask_all_zero False \
        --dynamic_sampling False \
        --sync_ref_model True \
        --beam_search True \
        --test_during_training False \
        --temperature 1.0 \
        --learning_rate 5e-6 \
        --add_gt False \
        --beta 0.01 \
        --dapo False \
        --output_dir ./output/${category}_RL \
        --wandb_run_name All_Beauty_RL_Dual \
        --sid_index_path ${SID_INDEX} \
        --item_meta_path ${ITEM_META}
done