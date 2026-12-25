"""Command line options shared by the scripts. The defaults are the settings of the paper."""
import argparse
import random
from os.path import join as pjoin

import numpy as np
import torch

from mdd.datasets import DATASETS


def base_parser(description, name):
    parser = argparse.ArgumentParser(description=description,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--name', default=name, help='name of the run')
    parser.add_argument('--dataset', default='t2m', choices=DATASETS, help='t2m is HumanML3D, kit is KIT-ML')
    parser.add_argument('--checkpoints_dir', default='./checkpoints', help='folder of all runs')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', help='torch device')
    parser.add_argument('--seed', type=int, default=3407, help='random seed')
    return parser


def add_training_options(parser, epochs, batch_size, milestones):
    parser.add_argument('--epochs', type=int, default=epochs, help='number of epochs')
    parser.add_argument('--batch_size', type=int, default=batch_size, help='batch size')
    parser.add_argument('--lr', type=float, default=2e-4, help='learning rate')
    parser.add_argument('--warm_up', type=int, default=2000, help='warm-up iterations')
    parser.add_argument('--milestones', type=int, nargs='+', default=milestones,
                        help='iterations at which the learning rate drops tenfold')
    parser.add_argument('--log_every', type=int, default=50, help='iterations between two log lines')
    parser.add_argument('--sample_every', type=int, default=10, help='epochs between two sets of sample videos')
    parser.add_argument('--resume', action='store_true', help='continue from the latest checkpoint')


def add_sampling_options(parser):
    parser.add_argument('--num_steps', type=int, default=10, help='inference steps')
    parser.add_argument('--cond_scale', type=float,
                        help='scale of classifier-free guidance, by default 4 for t2m and 2 for kit')
    parser.add_argument('--temperature', type=float, default=1., help='sampling temperature')


def parse(parser):
    """Parse the options, fix the seed, and return the options with the folder of the run."""
    opt = parser.parse_args()
    if getattr(opt, 'cond_scale', 0) is None:
        opt.cond_scale = DATASETS[opt.dataset].cond_scale
    random.seed(opt.seed)
    np.random.seed(opt.seed)
    torch.manual_seed(opt.seed)
    torch.set_float32_matmul_precision('high')  # faster on recent GPUs
    return opt, pjoin(opt.checkpoints_dir, opt.dataset, opt.name)
