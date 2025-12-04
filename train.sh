python main_selfplay.py --num-processes 200 --num-mini-batch 4 --sample-device cuda:0 \
  --num-steps 250 --num-env-steps 1000000000  --train-device-ids 0,1,2,3,4,5,6 \
  --backbone-lr 0.00001 --actor-lr 0.00002 --critic-lr 0.0001 \
  --kl-coef 0.01 --kl-target-start 0.005 --kl-target-end 0.05 \
  --entropy-coef 0.01 --entropy-target 0.4 --entropy-coef-alpha 0.1 \
  --temperature-start 4.0 --temperature-decay-steps 4000 \
  --base-model-interval 100000000 --eval-device cuda:7 --eval-episodes 40000 \
  --ckpt-start-path /home/user/projects/Chinese_Standard_Mahjong/checkpoints/2025-12-01-22-17-59/supervised_model_19.pth \