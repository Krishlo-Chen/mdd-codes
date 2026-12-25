"""Kinematic Chain Quantization (KCQ): encodes motion chain by chain into a single codebook."""
import torch
import torch.nn as nn

from mdd.datasets import DATASETS
from mdd.models.quantizer import Quantizer


class ResBlock(nn.Module):
    def __init__(self, dim, dilation, dropout=0.2):
        super().__init__()
        self.conv1 = nn.Conv1d(dim, dim, 3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv1d(dim, dim, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.dropout(self.conv2(torch.relu(self.conv1(torch.relu(x)))))


def res_blocks(dim, depth=3, dilation_growth=3):
    return nn.Sequential(*[ResBlock(dim, dilation_growth ** i) for i in reversed(range(depth))])


def downsample(dim):
    return nn.Sequential(nn.Conv1d(dim, dim, 4, stride=2, padding=1), res_blocks(dim))


def chain_masks(dataset):
    """Which pose features belong to each kinematic chain, as a (chains, dim_pose) mask."""
    info = DATASETS[dataset]
    n = info.num_joints
    # A pose is root (4) | joint positions (n-1)*3 | joint rotations (n-1)*6 | velocities n*3 | contacts (4)
    rotations, velocities = 4 + (n - 1) * 3, 4 + (n - 1) * 9
    masks = torch.zeros(len(info.chains), info.dim_pose)
    for i, chain in enumerate(info.chains):
        for joint in chain:
            masks[i, velocities + joint * 3:velocities + joint * 3 + 3] = 1
            if joint > 0:
                masks[i, 4 + (joint - 1) * 3:4 + joint * 3] = 1
                masks[i, rotations + (joint - 1) * 6:rotations + joint * 6] = 1
    masks[:3, :4] = 1  # legs and spine see the root
    masks[:2, -4:] = 1  # legs see the foot contacts
    return masks


class ChainEncoder(nn.Module):
    """Encodes each chain on its own, adds the chains up, then encodes the whole body."""

    def __init__(self, dataset, width, code_dim):
        super().__init__()
        dim = DATASETS[dataset].dim_pose
        self.register_buffer('masks', chain_masks(dataset)[..., None], persistent=False)
        num_chains = len(self.masks)
        self.chain_in = nn.ModuleList([nn.Conv1d(dim, width, 3, padding=1) for _ in range(num_chains)])
        self.chain_proj = nn.ModuleList([nn.Conv1d(width, dim, 1) for _ in range(num_chains)])
        self.chain_down = nn.ModuleList([downsample(dim) for _ in range(num_chains)])
        self.body_down = downsample(dim)
        self.out = nn.Conv1d(dim, code_dim, 3, padding=1)

    def forward(self, x):
        body = 0
        for mask, conv, proj, down in zip(self.masks, self.chain_in, self.chain_proj, self.chain_down):
            chain = proj(torch.relu(conv(x))) * mask
            body = body + down(chain) * mask
        return self.out(self.body_down(body))


class Decoder(nn.Module):
    def __init__(self, dim_pose, width, code_dim):
        super().__init__()
        layers = [nn.Conv1d(code_dim, width, 3, padding=1), nn.ReLU()]
        for _ in range(2):
            layers.append(nn.Sequential(res_blocks(width), nn.Upsample(scale_factor=2),
                                        nn.Conv1d(width, width, 3, padding=1)))
        layers += [nn.Conv1d(width, width, 3, padding=1), nn.ReLU(), nn.Conv1d(width, dim_pose, 3, padding=1)]
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class KCQ(nn.Module):
    """Motions are (B, frames, dim_pose), codes are (B, frames / 4)."""

    def __init__(self, dataset='t2m', num_codes=512, code_dim=512, width=512):
        super().__init__()
        self.encoder = ChainEncoder(dataset, width, code_dim)
        self.quantizer = Quantizer(num_codes, code_dim)
        self.decoder = Decoder(DATASETS[dataset].dim_pose, width, code_dim)

    def forward(self, motion):
        features = self.encoder(motion.transpose(1, 2).float())
        features, codes, commit_loss, perplexity = self.quantizer(features, temperature=0.5)
        return self.decoder(features).transpose(1, 2), codes, commit_loss, perplexity

    def encode(self, motion):
        return self.quantizer(self.encoder(motion.transpose(1, 2).float()))[1]

    def decode(self, codes):
        """Padded positions have code -1 and decode from a zero feature."""
        features = self.quantizer.lookup(codes.clamp(min=0)) * (codes >= 0).unsqueeze(-1)
        return self.decoder(features.transpose(1, 2)).transpose(1, 2)
