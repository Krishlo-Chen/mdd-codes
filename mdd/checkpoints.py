"""Saving and loading. A checkpoint is one file that also holds its configuration."""
import os
from os.path import join as pjoin

import torch

from mdd.models.kcq import KCQ
from mdd.models.length_estimator import LengthEstimator
from mdd.models.mddt import MDDT


def load(path, device):
    if not os.path.exists(path):
        raise FileNotFoundError(f'{path} does not exist. Train the model first, see README.md.')
    return torch.load(path, map_location=device)


def load_kcq(run_dir, device, name='best_fid'):
    """Returns the model and the mean and std that normalize its motions."""
    checkpoint = load(pjoin(run_dir, f'{name}.pt'), device)
    model = KCQ(**checkpoint['config'])
    model.load_state_dict(checkpoint['model'])
    print(f'Loaded KCQ from {run_dir}, epoch {checkpoint["epoch"]}')
    return model.to(device).eval(), checkpoint['mean'].cpu().numpy(), checkpoint['std'].cpu().numpy()


def load_mddt(run_dir, device, name='best_fid'):
    """Returns the model and the name of the KCQ run it was trained with."""
    checkpoint = load(pjoin(run_dir, f'{name}.pt'), device)
    model = MDDT(**checkpoint['config'])
    model.load_state_dict(checkpoint['model'], strict=False)  # CLIP is not in the file
    print(f'Loaded MDDT from {run_dir}, epoch {checkpoint["epoch"]}')
    return model.to(device).eval(), checkpoint['kcq_name']


def load_length_estimator(checkpoints_dir, device):
    checkpoint = load(pjoin(checkpoints_dir, 't2m', 'length_estimator', 'model', 'finest.tar'), device)
    model = LengthEstimator()
    model.load_state_dict(checkpoint['estimator'])
    return model.to(device).eval()
