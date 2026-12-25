"""Pretrained text and motion encoders of HumanML3D. They define all metrics except MPJPE."""
from os.path import join as pjoin

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

from mdd.datasets import DATASETS, UNIT_LENGTH
from mdd.utils.word_vectorizer import POS_TAGS


class MovementEncoder(nn.Module):
    def __init__(self, dim_in, dim=512):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv1d(dim_in, dim, 4, 2, 1), nn.Dropout(0.2), nn.LeakyReLU(0.2),
            nn.Conv1d(dim, dim, 4, 2, 1), nn.Dropout(0.2), nn.LeakyReLU(0.2))
        self.out_net = nn.Linear(dim, dim)

    def forward(self, x):
        return self.out_net(self.main(x.transpose(1, 2)).transpose(1, 2))


class GRUEncoder(nn.Module):
    """Sequence to one embedding. Sequences must be sorted from long to short."""

    def __init__(self, dim_in, dim, dim_out=512):
        super().__init__()
        self.input_emb = nn.Linear(dim_in, dim)
        self.gru = nn.GRU(dim, dim, batch_first=True, bidirectional=True)
        self.output_net = nn.Sequential(nn.Linear(dim * 2, dim), nn.LayerNorm(dim), nn.LeakyReLU(0.2),
                                        nn.Linear(dim, dim_out))
        self.hidden = nn.Parameter(torch.randn(2, 1, dim))

    def forward(self, x, lengths):
        packed = pack_padded_sequence(self.input_emb(x), lengths.tolist(), batch_first=True)
        _, last = self.gru(packed, self.hidden.repeat(1, len(x), 1))
        return self.output_net(torch.cat([last[0], last[1]], dim=-1))


class TextEncoder(GRUEncoder):
    def __init__(self, dim_word=300, dim=512):
        super().__init__(dim_word, dim)
        self.pos_emb = nn.Linear(len(POS_TAGS), dim_word)

    def forward(self, words, tags, lengths):
        return super().forward(words + self.pos_emb(tags), lengths)


class Evaluator:
    def __init__(self, dataset, device, checkpoints_dir='./checkpoints'):
        self.device = device
        self.movement = MovementEncoder(DATASETS[dataset].dim_pose - 4)
        self.motion = GRUEncoder(512, 1024)
        self.text = TextEncoder()
        path = pjoin(checkpoints_dir, dataset, 'text_mot_match', 'model', 'finest.tar')
        checkpoint = torch.load(path, map_location=device)
        for module, key in ((self.movement, 'movement_encoder'), (self.motion, 'motion_encoder'),
                            (self.text, 'text_encoder')):
            module.load_state_dict(checkpoint[key])
            module.to(device).eval()

    @torch.no_grad()
    def __call__(self, words, tags, num_tokens, motions, lengths):
        """Returns text and motion embeddings as arrays, both sorted by motion length."""
        order = torch.argsort(lengths.cpu(), descending=True)
        movements = self.movement(motions[..., :-4].float().to(self.device))
        motion = self.motion(movements[order], lengths.cpu()[order] // UNIT_LENGTH)
        text = self.text(words.float().to(self.device), tags.float().to(self.device), num_tokens)[order]
        return text.cpu().numpy(), motion.cpu().numpy()
