"""Evaluate the motion reconstruction of KCQ on the test set."""
from os.path import join as pjoin

from mdd.checkpoints import load_kcq
from mdd.datasets import eval_loader
from mdd.evaluation import evaluate_reconstruction, report
from mdd.models.evaluator import Evaluator
from mdd.options import base_parser, parse


def main():
    parser = base_parser(__doc__, name='kcq')
    parser.add_argument('--repeat', type=int, default=20, help='number of evaluations to average')
    opt, run_dir = parse(parser)

    kcq, _, _ = load_kcq(run_dir, opt.device)
    loader = eval_loader(opt.dataset, 'test', checkpoints_dir=opt.checkpoints_dir)
    evaluator = Evaluator(opt.dataset, opt.device, opt.checkpoints_dir)

    results = []
    for i in range(opt.repeat):
        results.append(evaluate_reconstruction(loader, evaluator, kcq, opt.dataset, opt.device))
        print(f'{i + 1}/{opt.repeat}  FID {results[-1]["FID"]:.3f}')
    report(results, pjoin(run_dir, 'eval.txt'))


if __name__ == '__main__':
    main()
