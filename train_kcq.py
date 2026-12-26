"""Stage 1: train the Kinematic Chain Quantization."""
from os.path import join as pjoin

import numpy as np

from mdd.datasets import DATASETS, MotionWindowDataset, eval_loader, scale_std, train_loader
from mdd.models.evaluator import Evaluator
from mdd.models.kcq import KCQ
from mdd.options import add_training_options, base_parser, parse
from mdd.training import KCQTrainer


def main():
    parser = base_parser(__doc__, name='kcq')
    add_training_options(parser, epochs=20, batch_size=256, lr=2e-4, eval_every=1)
    parser.add_argument('--window_size', type=int, default=64, help='frames per training window')
    parser.add_argument('--num_codes', type=int, default=512, help='size of the codebook')
    parser.add_argument('--code_dim', type=int, default=512, help='dimension of a code')
    parser.add_argument('--width', type=int, default=512, help='width of the network')
    parser.add_argument('--commit_weight', type=float, default=0.08, help='weight of the quantization loss')
    parser.add_argument('--position_weight', type=float, default=0.5, help='weight of the joint position loss')
    parser.add_argument('--feat_bias', type=float, default=25., help='weight of the root and contact features')
    opt, run_dir = parse(parser)

    info = DATASETS[opt.dataset]
    mean = np.load(pjoin(info.root, 'Mean.npy'))
    std = scale_std(np.load(pjoin(info.root, 'Std.npy')), info.num_joints, opt.feat_bias)
    train, val = (MotionWindowDataset(opt.dataset, split, mean, std, opt.window_size) for split in ('train', 'val'))

    model = KCQ(opt.dataset, opt.num_codes, opt.code_dim, opt.width)
    loader = train_loader(train, opt.batch_size)
    trainer = KCQTrainer(model, opt, run_dir, len(loader), mean, std)
    if opt.resume:
        trainer.resume()
    trainer.fit(loader, train_loader(val, opt.batch_size),
                eval_loader(opt.dataset, 'val', checkpoints_dir=opt.checkpoints_dir),
                Evaluator(opt.dataset, opt.device, opt.checkpoints_dir))


if __name__ == '__main__':
    main()
