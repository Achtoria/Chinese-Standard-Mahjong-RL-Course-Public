python main_selfplay.py --num-processes 200 --num-mini-batch 24 --sample-device cuda:0 \
  --num-steps 1000 --num-env-steps 1000000000 --kl-coef 0 --train-device-ids 0,1,2,3 \
  --lr 0.00002 \
  --ckpt-start-path /home/user/projects/Chinese_Standard_Mahjong/checkpoints/2025-12-01-22-17-59/supervised_model_19.pth \