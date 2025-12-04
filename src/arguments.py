import argparse

import torch


def get_args():
    parser = argparse.ArgumentParser(description='RL')
    parser.add_argument(
        '--algo', default='ppo', help='algorithm to use: ppo')
    parser.add_argument(
        '--backbone-lr', type=float, default=1e-4, help='learning rate for backbone (default: 1e-4)')
    parser.add_argument(
        '--actor-lr', type=float, default=1e-4, help='learning rate for actor head (default: 1e-4)')
    parser.add_argument(
        '--critic-lr', type=float, default=1e-4, help='learning rate for critic head (default: 1e-4)')
    parser.add_argument(
        '--eps',
        type=float,
        default=1e-5,
        help='RMSprop optimizer epsilon (default: 1e-5)')
    parser.add_argument(
        '--gamma',
        type=float,
        default=1.0,
        help="discount factor for rewards (default: 1.0, cause we use state that can' t act in Rollouts.)")
    parser.add_argument(
        '--use-gae',
        action='store_true',
        default=True,
        help='use generalized advantage estimation')
    parser.add_argument(
        '--gae-lambda',
        type=float,
        default=0.95,
        help='gae lambda parameter (default: 0.95)')
    parser.add_argument(
        '--entropy-coef',
        type=float,
        default=0.1,
        help='entropy term coefficient (default: 0.1)')
    parser.add_argument(
        '--entropy-target',
        type=float,
        default=0.4,
        help='entropy target (default: 0.4)')
    parser.add_argument(
        '--entropy-coef-alpha', 
        type=float,
        default=1.0,
        help='entropy coef update constant (default: 1.0)')
    parser.add_argument(
        '--value-loss-coef',
        type=float,
        default=0.5,
        help='value loss coefficient (default: 0.5)')
    parser.add_argument(
        '--kl-coef',
        type=float,
        default=0.1,
        help='kl loss coefficient of reference policy (default: 0.1)')
    parser.add_argument(
        '--kl-target-start', 
        type=float,
        default=0.005,
        help='start kl target (default: 0.005)')
    parser.add_argument(
        '--kl-target-end', 
        type=float,
        default=0.05,
        help='end kl target (default: 0.05)')
    parser.add_argument(
        '--temperature-start',
        type=float, 
        default=1.5, 
        help='start temperature (default: 1.5)')
    parser.add_argument(
        '--temperature-decay-steps',
        type=int,
        default=100,
        help='number of ppo iterations to decay temperature (default: 100)')
    parser.add_argument(
        '--max-grad-norm',
        type=float,
        default=0.5,
        help='max norm of gradients (default: 0.5)')
    parser.add_argument(
        '--warmup-steps',
        type=int,
        default=1e3,
        help='number of warmup steps (default: 2e3)')
    parser.add_argument(
        '--seed', type=int, default=1, help='random seed (default: 1)')
    parser.add_argument(
        '--cuda-deterministic',
        action='store_true',
        default=False,
        help="sets flags for determinism when using CUDA (potentially slow!)")
    parser.add_argument(
        '--num-processes',
        type=int,
        default=60,
        help='how many training CPU processes to use (default: 30)')
    parser.add_argument(
        '--num-steps',
        type=int,
        default=100,
        help='number of forward steps in A2C (default: 100)')
    parser.add_argument(
        '--ppo-epoch',
        type=int,
        default=4,
        help='number of ppo epochs (default: 4)')
    parser.add_argument(
        '--num-mini-batch',
        type=int,
        default=16,
        help='number of batches for ppo (default: 32)')
    parser.add_argument(
        '--clip-param',
        type=float,
        default=0.05,
        help='ppo clip parameter (default: 0.05)')
    parser.add_argument(
        '--save-interval',
        type=int,
        default=10000000,
        help='save interval, one save per n total timesteps (default: 1000000)')
    parser.add_argument(
        '--eval-interval',
        type=int,
        default=20000000,
        help='eval interval, one eval per n total timesteps (default: 1000000)')
    parser.add_argument(
        '--base-model-interval',
        type=int,
        default=100000000,
        help='base model interval, one base model per n total timesteps (default: 100000000)')
    parser.add_argument(
        '--eval-episodes',
        type=int,
        default=20000,
        help='number of total episodes to evaluate (default: 20000)')
    parser.add_argument(
        '--num-env-steps',
        type=int,
        default=1e8,
        help='number of environment steps to train (default: 1e8)')
    parser.add_argument(
        '--env-name',
        default='Chinese-Standard-Mahjong',
        help='environment to train on (default: Chinese-Standard-Mahjong)')
    parser.add_argument(
        '--save-dir',
        default='./results/',
        help='directory to save agent logs (default: ./results/)')
    parser.add_argument(
        '--no-cuda',
        action='store_true',
        default=False,
        help='disables CUDA training')
    parser.add_argument(
        '--sample-device',
        default='cuda:0',
        help='device to use for training (default: cuda:0)')
    parser.add_argument(
        '--eval-device',
        default='cuda:0',
        help='device to use for evaluation (default: cuda:0)')
    parser.add_argument(
        '--train-device-ids',
        default=None,
        help='device ids to use for multi gpu training (e.g.: 0,1,2,3, default: None)')
    parser.add_argument(
        '--use-linear-lr-decay',
        action='store_true',
        default=False,
        help='use a linear schedule on the learning rate')
    parser.add_argument(
        '--ckpt-start-path',
        default=None)
    args = parser.parse_args()

    args.cuda = not args.no_cuda and torch.cuda.is_available()

    assert args.algo in ['ppo']

    return args
