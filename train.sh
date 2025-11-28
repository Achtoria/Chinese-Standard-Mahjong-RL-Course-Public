python main_selfplay.py --num-processes 200 --num-mini-batch 12 --sample-device cuda:0 \
  --num-steps 1000 --num-env-steps 1000000000 --kl-coef 0 --train-device-ids 0,1,2,3,4,5,6,7