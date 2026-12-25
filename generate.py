"""Generate motions from text, as joint positions (.npy), skeletons (.bvh) and previews (.mp4)."""
import os
from os.path import join as pjoin

import numpy as np
import torch
from torch.distributions.categorical import Categorical

from mdd.checkpoints import load_kcq, load_length_estimator, load_mddt
from mdd.datasets import DATASETS, MAX_MOTION_LENGTH, UNIT_LENGTH
from mdd.options import add_sampling_options, base_parser, parse
from mdd.utils.bvh import save_bvh
from mdd.utils.motion import pose_to_joints
from mdd.utils.plot import save_video


def read_prompts(opt):
    """Returns texts and their lengths in frames. A length of 0 means that it is not given."""
    if opt.text:
        return [opt.text], [opt.length]
    texts, lengths = [], []
    with open(opt.text_file, encoding='utf-8') as f:
        for line in filter(None, map(str.strip, f)):
            text, _, length = line.partition('#')
            texts.append(text)
            lengths.append(int(length) if length.isdigit() else opt.length)
    return texts, lengths


def main():
    parser = base_parser(__doc__, name='mddt')
    add_sampling_options(parser)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--text', help='one sentence')
    source.add_argument('--text_file', help='a file with one "text#frames" per line, where #frames is optional')
    parser.add_argument('--length', type=int, default=0,
                        help='frames per motion, up to 196. By default it is estimated from the text')
    parser.add_argument('--repeat', type=int, default=1, help='motions per sentence')
    parser.add_argument('--output', default='./generation', help='output folder')
    opt, run_dir = parse(parser)
    info = DATASETS[opt.dataset]
    texts, lengths = read_prompts(opt)
    if 0 in lengths and opt.dataset != 't2m':
        parser.error('the length estimator only covers HumanML3D, please set the length')

    mddt, kcq_name = load_mddt(run_dir, opt.device)
    kcq, mean, std = load_kcq(pjoin(opt.checkpoints_dir, opt.dataset, kcq_name), opt.device)

    if 0 in lengths:
        estimator = load_length_estimator(opt.checkpoints_dir, opt.device)
        with torch.no_grad():
            estimated = Categorical(logits=estimator(mddt.encode_text(texts))).sample() * UNIT_LENGTH
        lengths = [length or max(int(e), UNIT_LENGTH) for length, e in zip(lengths, estimated)]
    lengths = [min(length, MAX_MOTION_LENGTH) // UNIT_LENGTH for length in lengths]

    os.makedirs(opt.output, exist_ok=True)
    for r in range(opt.repeat):
        codes = mddt.generate(texts, torch.tensor(lengths, device=opt.device), opt.num_steps, opt.cond_scale,
                              opt.temperature)
        with torch.no_grad():
            poses = kcq.decode(codes).cpu().numpy() * std + mean
        for i, (text, pose, length) in enumerate(zip(texts, poses, lengths)):
            joints = pose_to_joints(torch.from_numpy(pose[:length * UNIT_LENGTH]), info.num_joints).numpy()
            path = pjoin(opt.output, f'{i:03d}_{r}')
            if opt.dataset == 't2m':  # fits a skeleton and keeps the feet from sliding
                joints = save_bvh(path + '.bvh', joints, info.fps)
            np.save(path + '.npy', joints)
            save_video(path + '.mp4', joints, info, text)
            print(f'{path}  {length * UNIT_LENGTH} frames  {text}')


if __name__ == '__main__':
    main()
