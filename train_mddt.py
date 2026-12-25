"""Stage 2: train the Masked Deconstructed Diffusion Transformer."""
from os.path import join as pjoin

from mdd.checkpoints import load_kcq
from mdd.datasets import TextMotionDataset, eval_loader, train_loader
from mdd.models.evaluator import Evaluator
from mdd.models.mddt import MDDT
from mdd.options import add_training_options, base_parser, parse
from mdd.training import MDDTTrainer


def main():
    parser = base_parser(__doc__, name='mddt')
    add_training_options(parser, epochs=500, batch_size=64, milestones=[50_000])
    parser.add_argument('--kcq_name', default='kcq', help='name of the KCQ run')
    parser.add_argument('--num_steps', type=int, default=10, help='diffusion steps')
    parser.add_argument('--latent_dim', type=int, default=384, help='dimension of the transformer')
    parser.add_argument('--ff_size', type=int, default=1024, help='dimension of the feed-forward layers')
    parser.add_argument('--num_layers', type=int, default=6, help='number of layers')
    parser.add_argument('--num_heads', type=int, default=6, help='number of attention heads')
    parser.add_argument('--dropout', type=float, default=0.2, help='dropout')
    parser.add_argument('--cond_drop_prob', type=float, default=0.1, help='how often the text is dropped')
    opt, run_dir = parse(parser)

    kcq, mean, std = load_kcq(pjoin(opt.checkpoints_dir, opt.dataset, opt.kcq_name), opt.device)
    train, val = (TextMotionDataset(opt.dataset, split, mean, std) for split in ('train', 'val'))

    config = {'num_codes': kcq.quantizer.num_codes, 'code_dim': kcq.quantizer.code_dim,
              **{key: getattr(opt, key) for key in ('latent_dim', 'ff_size', 'num_layers', 'num_heads',
                                                    'dropout', 'cond_drop_prob')}}
    trainer = MDDTTrainer(MDDT(**config), opt, run_dir, opt.device, config, kcq, train.inv_transform)
    if opt.resume:
        trainer.resume()
    trainer.fit(train_loader(train, opt.batch_size), train_loader(val, opt.batch_size),
                eval_loader(opt.dataset, 'val', checkpoints_dir=opt.checkpoints_dir),
                Evaluator(opt.dataset, opt.device, opt.checkpoints_dir))


if __name__ == '__main__':
    main()
