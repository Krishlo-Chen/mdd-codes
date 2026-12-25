"""Metrics of text-to-motion generation and motion reconstruction."""
import numpy as np
import torch
from scipy import linalg
from scipy.spatial.distance import cdist

from mdd.datasets import DATASETS, UNIT_LENGTH
from mdd.utils.motion import pose_to_joints


def frechet_distance(a, b):
    mean_a, mean_b = a.mean(axis=0), b.mean(axis=0)
    cov_a, cov_b = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    root = linalg.sqrtm(cov_a @ cov_b)
    if not np.isfinite(root).all():
        eps = np.eye(len(cov_a)) * 1e-6
        root = linalg.sqrtm((cov_a + eps) @ (cov_b + eps))
    return ((mean_a - mean_b) ** 2).sum() + np.trace(cov_a + cov_b - 2 * root.real)


def mean_pair_distance(x, num_pairs):
    """Average distance between random pairs along the second to last axis."""
    first, second = (np.random.choice(x.shape[-2], num_pairs, replace=False) for _ in range(2))
    return np.linalg.norm(x[..., first, :] - x[..., second, :], axis=-1).mean()


@torch.no_grad()
def evaluate(loader, evaluator, predict):
    """Compare predicted motions with real ones.

    predict(texts, motions, lengths) returns normalized motions.
    Returns the metrics of the predictions, and those of the real motions with the prefix "real ".
    """
    embeddings = {'': [], 'real ': []}
    ranks, matching = {'': [], 'real ': []}, {'': [], 'real ': []}
    for words, tags, num_tokens, texts, motions, lengths in loader:
        predictions = predict(texts, motions, lengths)
        for key, x in (('', predictions), ('real ', motions)):
            text, motion = evaluator(words, tags, num_tokens, x, lengths)
            distance = cdist(text, motion)
            correct = distance.diagonal()
            embeddings[key].append(motion)
            matching[key].append(correct)
            ranks[key].append((distance < correct[:, None]).sum(axis=1))

    embeddings = {key: np.concatenate(value) for key, value in embeddings.items()}
    result = {'FID': frechet_distance(embeddings['real '], embeddings[''])}
    for key, x in embeddings.items():
        rank = np.concatenate(ranks[key])
        for k in (1, 2, 3):
            result[f'{key}Top{k}'] = (rank < k).mean()
        result[f'{key}Matching'] = np.concatenate(matching[key]).mean()
        result[f'{key}Diversity'] = mean_pair_distance(x, 300 if len(x) > 300 else 100)
    return {key: float(value) for key, value in result.items()}


class CodebookUsage:
    """Share of the codebook that appears in a batch, averaged over batches, in percent."""

    def __init__(self, num_codes):
        self.num_codes, self.values = num_codes, []

    def add(self, codes):
        self.values.append(100 * len(codes[codes >= 0].unique()) / self.num_codes)

    def mean(self):
        return np.mean(self.values)


@torch.no_grad()
def evaluate_reconstruction(loader, evaluator, kcq, dataset, device):
    """Metrics of KCQ, with the joint error in millimeters for HumanML3D."""
    num_joints = DATASETS[dataset].num_joints
    usage, perplexities, errors = CodebookUsage(kcq.quantizer.num_codes), [], []

    def predict(texts, motions, lengths):
        motions = motions.to(device).float()
        predictions, codes, _, perplexity = kcq(motions)
        usage.add(codes)
        perplexities.append(perplexity.item())
        for real, fake, length in zip(motions, predictions, lengths):
            real, fake = (loader.dataset.inv_transform(x[:length].cpu().double().numpy()) for x in (real, fake))
            real, fake = (pose_to_joints(torch.from_numpy(x), num_joints) for x in (real, fake))
            difference = (real - real[:, :1]) - (fake - fake[:, :1])
            errors.append(difference.norm(dim=-1).mean(-1))
        return predictions

    kcq.eval()
    result = evaluate(loader, evaluator, predict)
    result['MPJPE'] = torch.cat(errors).mean().item() * (1000 if dataset == 't2m' else 1)
    result['Codebook usage'] = usage.mean()
    result['Perplexity'] = np.mean(perplexities)
    return result


@torch.no_grad()
def evaluate_generation(loader, evaluator, mddt, kcq, device, num_steps, cond_scale, temperature=1.,
                        multimodality=True):
    """Metrics of MDDT. MultiModality uses 30 samples for each text of the first three batches."""
    usage = CodebookUsage(kcq.quantizer.num_codes)

    def predict(texts, motions, lengths):
        codes = mddt.generate(texts, lengths.to(device) // UNIT_LENGTH, num_steps, cond_scale, temperature)
        usage.add(codes)
        return kcq.decode(codes)

    mddt.eval()
    kcq.eval()
    result = evaluate(loader, evaluator, predict)
    if multimodality:
        spread = []
        for i, (words, tags, num_tokens, texts, motions, lengths) in enumerate(loader):
            if i == 3:
                break
            samples = [evaluator(words, tags, num_tokens, predict(texts, motions, lengths), lengths)[1]
                       for _ in range(30)]
            spread.append(np.stack(samples, axis=1))
        result['MultiModality'] = mean_pair_distance(np.concatenate(spread), 10)
    result['Codebook usage'] = usage.mean()
    return result


def report(results, log_path):
    """Print and save the mean and the 95% confidence interval over repeated evaluations."""
    lines = []
    for key in results[0]:
        values = [result[key] for result in results]
        interval = 1.96 * np.std(values) / np.sqrt(len(values))
        lines.append(f'{key:<16} {np.mean(values):8.3f} ± {interval:.3f}')
    text = '\n'.join(lines)
    print(text)
    with open(log_path, 'w', encoding='utf-8') as f:
        f.write(text + '\n')
