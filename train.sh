python main_selfplay.py --num-processes 200 --num-mini-batch 12 --sample-device cuda:0 \
  --num-steps 1000 --num-env-steps 1000000000  --train-device-ids 0,1,2,3,4,5,6,7 \
  --lr 0.00005 --kl-coef 0.01 --kl-target-start 0.005 --kl-target-end 0.05 \
  --base_model_interval 200000000 --eval-device cuda:7 --eval-episodes 50000 \
  --ckpt-start-path /home/user/projects/Chinese_Standard_Mahjong/checkpoints/2025-12-01-22-17-59/supervised_model_19.pth \