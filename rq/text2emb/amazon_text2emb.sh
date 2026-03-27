# 强制指定单卡运行

accelerate launch --num_processes 1 rq/text2emb/amazon_text2emb.py \
    --dataset All_Beauty \
    --root ./data/Amazon18/All_Beauty \
    --plm_name qwen \
    --plm_checkpoint /root/autodl-tmp/MiniOneRec/Qwen2.5-1.5B-Instruct
