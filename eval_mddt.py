"""Evaluate text-to-motion generation on the test set."""
from os.path import join as pjoin

from mdd.checkpoints import load_kcq, load_mddt
from mdd.datasets import eval_loader
from mdd.evaluation import evaluate_generation, report
from mdd.models.evaluator import Evaluator
from mdd.options import add_sampling_options, base_parser, parse


def main():
    parser = base_parser(__doc__, name='mddt')
    add_sampling_options(parser)
    parser.add_argument('--repeat', type=int, default=20, help='number of evaluations to average')
    opt, run_dir = parse(parser)

    mddt, kcq_name = load_mddt(run_dir, opt.device)
    kcq, _, _ = load_kcq(pjoin(opt.checkpoints_dir, opt.dataset, kcq_name), opt.device)
    loader = eval_loader(opt.dataset, 'test', checkpoints_dir=opt.checkpoints_dir)
    evaluator = Evaluator(opt.dataset, opt.device, opt.checkpoints_dir)

    results = []
    for i in range(opt.repeat):
        results.append(evaluate_generation(loader, evaluator, mddt, kcq, opt.device, opt.num_steps,
                                           opt.cond_scale, opt.temperature))
        print(f'{i + 1}/{opt.repeat}  FID {results[-1]["FID"]:.3f}  Top1 {results[-1]["Top1"]:.3f}')
    report(results, pjoin(run_dir, f'eval_steps{opt.num_steps}_scale{opt.cond_scale:g}.txt'))


if __name__ == '__main__':
    main()
