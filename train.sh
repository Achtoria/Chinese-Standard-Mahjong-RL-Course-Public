python main_selfplay.py --num-processes 200 --num-mini-batch 4 --sample-device cuda:0 \
  --clip-param 0.1 \
  --num-steps 250 --num-env-steps 1000000000  --train-device-ids 0,1,2,3,4,5,6 \
  --backbone-lr 0.000005 --actor-lr 0.00002 --critic-lr 0.0001 \
  --kl-coef 0.01 --kl-target-start 0.01 --kl-target-end 0.20 \
  --entropy-coef 0.05 --entropy-target 0.3 --entropy-coef-alpha 0.1 \
  --temperature-start 1.35 --temperature-decay-steps 4000 \
  --base-model-interval 250000000 --eval-device cuda:7 --eval-episodes 40000 \
  --save-interval 50000000 \
  --ckpt-start-path /home/user/projects/Chinese_Standard_Mahjong/results/best/2025-12-07-17-40-15/eval/temp_1200.pt \