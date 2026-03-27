python rq/rqvae.py \
      --data_path ./data/Amazon18/All_Beauty/All_Beauty.emb-qwen-td.npy \
      --ckpt_dir ./output/All_Beauty \
      --lr 1e-3 \
      --epochs 1000 \
      --batch_size 2048 \
      --num_emb_list 32 32 32

