"""HumanML3D and KIT-ML: constants, datasets and data loaders."""
import os
import random
from dataclasses import dataclass
from os.path import join as pjoin

import numpy as np
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.dataloader import default_collate
from tqdm import tqdm

from mdd.utils.word_vectorizer import WordVectorizer

UNIT_LENGTH = 4  # frames per motion code
MAX_MOTION_LENGTH = 196
MAX_TEXT_LENGTH = 20


@dataclass(frozen=True)
class DatasetInfo:
    root: str
    num_joints: int
    dim_pose: int
    fps: float
    min_length: int
    cond_scale: float  # guidance scale used for sampling
    plot_radius: float  # visible range in the unit of the dataset, meters or millimeters
    chains: tuple  # right leg, left leg, spine, right arm, left arm


DATASETS = {
    't2m': DatasetInfo(
        root='./dataset/HumanML3D', num_joints=22, dim_pose=263, fps=20, min_length=40,
        cond_scale=6, plot_radius=2,
        chains=((0, 2, 5, 8, 11), (0, 1, 4, 7, 10), (0, 3, 6, 9, 12, 15),
                (9, 14, 17, 19, 21), (9, 13, 16, 18, 20))),
    'kit': DatasetInfo(
        root='./dataset/KIT-ML', num_joints=21, dim_pose=251, fps=12.5, min_length=24,
        cond_scale=2, plot_radius=1200,
        chains=((0, 11, 12, 13, 14, 15), (0, 16, 17, 18, 19, 20), (0, 1, 2, 3, 4),
                (3, 5, 6, 7), (3, 8, 9, 10))),
}


def read_split(root, split):
    with open(pjoin(root, f'{split}.txt')) as f:
        return [line.strip() for line in f if line.strip()]


def scale_std(std, num_joints, feat_bias):
    """Give the root and foot contact features more weight by shrinking their std."""
    std = std.copy()
    std[:4] /= feat_bias  # root rotation, velocity and height
    std[4 + (num_joints - 1) * 9 + num_joints * 3:] /= feat_bias  # foot contacts
    return std


class NormalizedDataset(Dataset):
    mean: np.ndarray
    std: np.ndarray

    def transform(self, motion):
        return (motion - self.mean) / self.std

    def inv_transform(self, motion):
        return motion * self.std + self.mean


class MotionWindowDataset(NormalizedDataset):
    """Fixed-length motion windows, used to train KCQ."""

    def __init__(self, dataset, split, mean, std, window_size):
        root = DATASETS[dataset].root
        self.mean, self.std, self.window_size = mean, std, window_size

        self.motions = []
        for name in tqdm(read_split(root, split), desc=f'Loading {split} motions'):
            path = pjoin(root, 'new_joint_vecs', f'{name}.npy')
            if not os.path.exists(path):  # some KIT-ML motions are missing
                continue
            motion = np.load(path)
            if len(motion) >= window_size:
                self.motions.append(motion)
        self.starts = np.cumsum([0] + [len(m) - window_size for m in self.motions])
        print(f'{len(self.motions)} motions, {len(self)} windows')

    def __len__(self):
        return self.starts[-1]

    def __getitem__(self, item):
        index = np.searchsorted(self.starts, item, side='right') - 1
        start = item - self.starts[index]
        return self.transform(self.motions[index][start:start + self.window_size])


def load_text_motions(dataset, split):
    """Read every motion with its captions. A caption with a time range becomes its own clip."""
    info = DATASETS[dataset]

    def valid(motion):
        return info.min_length <= len(motion) < 200

    samples = []
    for name in tqdm(read_split(info.root, split), desc=f'Loading {split} texts and motions'):
        motion_path = pjoin(info.root, 'new_joint_vecs', f'{name}.npy')
        text_path = pjoin(info.root, 'texts', f'{name}.txt')
        if not (os.path.exists(motion_path) and os.path.exists(text_path)):
            continue
        motion = np.load(motion_path)
        if not valid(motion):
            continue

        full_texts = []
        with open(text_path, encoding='utf-8') as f:
            for line in f:
                fields = line.strip().split('#')
                if len(fields) != 4:  # a few captions in KIT-ML are broken
                    continue
                caption, tokens, start, end = fields
                text = (caption, tokens.split(' '))
                start, end = np.nan_to_num(float(start)), np.nan_to_num(float(end))
                if start == 0 and end == 0:
                    full_texts.append(text)
                else:
                    clip = motion[int(start * 20):int(end * 20)]
                    if valid(clip):
                        samples.append((clip, [text]))
        if full_texts:
            samples.append((motion, full_texts))
    return samples


class TextMotionDataset(NormalizedDataset):
    """Captions and motions, used to train MDDT."""

    def __init__(self, dataset, split, mean, std):
        self.mean, self.std = mean, std
        self.samples = load_text_motions(dataset, split)

    def __len__(self):
        return len(self.samples)

    def sample(self, item):
        motion, texts = self.samples[item]
        caption, tokens = random.choice(texts)

        # Crop to a multiple of the unit length, and drop one more unit for a third of the samples.
        length = (len(motion) // UNIT_LENGTH - np.random.choice([0, 0, 1])) * UNIT_LENGTH
        start = random.randint(0, len(motion) - length)
        motion = self.transform(motion[start:start + length])
        if length < MAX_MOTION_LENGTH:
            motion = np.concatenate([motion, np.zeros((MAX_MOTION_LENGTH - length, motion.shape[1]))])
        return caption, tokens, motion, length

    def __getitem__(self, item):
        caption, _, motion, length = self.sample(item)
        return caption, motion, length


class EvalDataset(TextMotionDataset):
    """Adds the word features that the evaluation networks need."""

    def __init__(self, dataset, split, mean, std):
        super().__init__(dataset, split, mean, std)
        self.samples.sort(key=lambda sample: len(sample[0]))
        self.vectorizer = WordVectorizer('./glove', 'our_vab')

    def __getitem__(self, item):
        caption, tokens, motion, length = self.sample(item)
        tokens = ['sos/OTHER'] + tokens[:MAX_TEXT_LENGTH] + ['eos/OTHER']
        num_tokens = len(tokens)
        tokens += ['unk/OTHER'] * (MAX_TEXT_LENGTH + 2 - num_tokens)
        words, tags = zip(*(self.vectorizer[token] for token in tokens))
        return np.stack(words), np.stack(tags), num_tokens, caption, motion, length


def collate_by_text_length(batch):
    """The text encoder expects captions sorted from long to short."""
    return default_collate(sorted(batch, key=lambda sample: sample[2], reverse=True))


def train_loader(dataset, batch_size):
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=4,
                      pin_memory=True)


def eval_loader(dataset, split, batch_size=32, checkpoints_dir='./checkpoints'):
    """R-Precision ranks each motion within its batch, so the standard protocol fixes 32."""
    meta = pjoin(checkpoints_dir, dataset, 'Comp_v6_KLD005', 'meta')
    data = EvalDataset(dataset, split, np.load(pjoin(meta, 'mean.npy')), np.load(pjoin(meta, 'std.npy')))
    return DataLoader(data, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=4,
                      collate_fn=collate_by_text_length)
