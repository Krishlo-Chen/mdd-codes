"""Training loops of KCQ and MDDT."""
import copy
import math
import os
import time
from collections import defaultdict
from os.path import join as pjoin

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.tensorboard import SummaryWriter

from mdd.datasets import DATASETS, UNIT_LENGTH
from mdd.evaluation import evaluate
from mdd.utils.motion import pose_to_joints
from mdd.utils.plot import save_video


class Trainer:
    """Shared loop: train, evaluate, and keep the latest and the best checkpoint."""

    def __init__(self, model, opt, run_dir, batches_per_epoch, weight_decay=0.):
        self.model, self.opt, self.run_dir = model.to(opt.device), opt, run_dir
        self.eval_model = self.model
        self.info = DATASETS[opt.dataset]
        self.total_iterations = opt.epochs * batches_per_epoch
        parameters = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = AdamW(parameters, lr=opt.lr, betas=(0.9, 0.99), weight_decay=weight_decay)
        self.scheduler = LambdaLR(self.optimizer, self.lr_factor)
        self.writer = SummaryWriter(pjoin(run_dir, 'log'))
        self.epoch = self.iteration = 0
        self.best_fid = float('inf')

    def lr_factor(self, iteration):
        """Linear warm-up, then a cosine decay to 1%."""
        warm_up = min(1, (iteration + 1) / self.opt.warm_up)
        progress = min(1, iteration / self.total_iterations)
        return warm_up * (0.01 + 0.99 * (1 + math.cos(math.pi * progress)) / 2)

    # Each trainer defines the following methods.
    def losses(self, model, batch):
        """A dictionary with the total 'loss' and other values to log."""
        raise NotImplementedError

    def predict(self, texts, motions, lengths):
        raise NotImplementedError

    def checkpoint(self):
        """Everything that is needed to use the model."""
        raise NotImplementedError

    def inv_transform(self, motion):
        raise NotImplementedError

    def after_step(self):
        pass

    def save_training_state(self):
        weights = {k: v for k, v in self.model.state_dict().items() if not k.startswith('clip.')}
        torch.save({**self.checkpoint(), 'training': {
            'model': weights, 'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(), 'iteration': self.iteration, 'best_fid': self.best_fid,
        }}, pjoin(self.run_dir, 'latest.pt'))

    def resume(self):
        checkpoint = torch.load(pjoin(self.run_dir, 'latest.pt'), map_location=self.opt.device)
        state = checkpoint['training']
        self.model.load_state_dict(state['model'], strict=False)
        self.eval_model.load_state_dict(checkpoint['model'], strict=False)
        self.optimizer.load_state_dict(state['optimizer'])
        self.scheduler.load_state_dict(state['scheduler'])
        self.epoch, self.iteration = checkpoint['epoch'], state['iteration']
        self.best_fid = state['best_fid']
        print(f'Resumed from epoch {self.epoch}')

    def log(self, prefix, values, step):
        values = {key: float(value) for key, value in values.items()}
        for key, value in values.items():
            self.writer.add_scalar(f'{prefix}/{key}', value, step)
        print(f'[{prefix} {step}] ' + '  '.join(f'{key} {value:.4f}' for key, value in values.items()),
              flush=True)

    def fit(self, train_loader, val_loader, eval_loader, evaluator):
        while self.epoch < self.opt.epochs:
            self.train_epoch(train_loader)
            self.epoch += 1
            self.eval_model.eval()
            if self.epoch % self.opt.eval_every == 0 or self.epoch == self.opt.epochs:
                self.validate(val_loader)
                result = evaluate(eval_loader, evaluator, self.predict)
                self.log('Eval', result, self.epoch)
                if result['FID'] < self.best_fid:
                    self.best_fid = result['FID']
                    torch.save(self.checkpoint(), pjoin(self.run_dir, 'best_fid.pt'))
            if self.epoch % self.opt.sample_every == 0:
                self.save_samples(eval_loader)
            self.save_training_state()

    def train_epoch(self, loader):
        self.model.train()
        totals, start = defaultdict(float), time.time()
        for batch in loader:
            losses = self.losses(self.model, batch)
            self.optimizer.zero_grad()
            losses['loss'].backward()
            self.optimizer.step()
            self.scheduler.step()
            self.iteration += 1
            self.after_step()
            for key, value in losses.items():
                totals[key] += value.detach() / self.opt.log_every
            if self.iteration % self.opt.log_every == 0:
                totals['lr'] = self.optimizer.param_groups[0]['lr']
                self.log('Train', totals, self.iteration)
                totals = defaultdict(float)
        print(f'Epoch {self.epoch + 1} of {self.opt.epochs} took {(time.time() - start) / 60:.1f} min')

    @torch.no_grad()
    def validate(self, loader):
        totals = defaultdict(list)
        for batch in loader:
            for key, value in self.losses(self.eval_model, batch).items():
                totals[key].append(value.item())
        self.log('Val', {key: np.mean(value) for key, value in totals.items()}, self.epoch)

    @torch.no_grad()
    def save_samples(self, loader, num_samples=3):
        """Save a few predictions as videos."""
        folder = pjoin(self.run_dir, 'samples', f'epoch_{self.epoch:04d}')
        os.makedirs(folder, exist_ok=True)
        *_, texts, motions, lengths = next(iter(loader))
        motions = self.predict(texts, motions, lengths)
        for i in range(num_samples):
            pose = torch.from_numpy(self.inv_transform(motions[i, :lengths[i]].cpu().numpy()))
            joints = pose_to_joints(pose, self.info.num_joints).numpy()
            save_video(pjoin(folder, f'{i}.mp4'), joints, self.info, texts[i])


class KCQTrainer(Trainer):
    def __init__(self, model, opt, run_dir, batches_per_epoch, mean, std):
        super().__init__(model, opt, run_dir, batches_per_epoch)
        self.mean, self.std = mean, std

    def losses(self, model, motions):
        motions = motions.to(self.opt.device).float()
        predictions, _, commit, perplexity = model(motions)
        reconstruction = F.smooth_l1_loss(predictions, motions)
        joints = slice(4, 4 + (self.info.num_joints - 1) * 3)
        position = F.smooth_l1_loss(predictions[..., joints], motions[..., joints])
        loss = reconstruction + self.opt.position_weight * position + self.opt.commit_weight * commit
        return {'loss': loss, 'reconstruction': reconstruction, 'position': position, 'commit': commit,
                'perplexity': perplexity}

    def predict(self, texts, motions, lengths):
        return self.model(motions.to(self.opt.device).float())[0]

    def inv_transform(self, motion):
        return motion * self.std + self.mean

    def checkpoint(self):
        return {'config': {'dataset': self.opt.dataset, 'num_codes': self.opt.num_codes,
                           'code_dim': self.opt.code_dim, 'width': self.opt.width},
                'model': self.model.state_dict(), 'epoch': self.epoch,
                'mean': torch.from_numpy(self.mean), 'std': torch.from_numpy(self.std)}


class MDDTTrainer(Trainer):
    def __init__(self, model, opt, run_dir, batches_per_epoch, config, kcq, inv_transform):
        super().__init__(model, opt, run_dir, batches_per_epoch, weight_decay=1e-5)
        self.config, self.kcq, self.inv_transform = config, kcq, inv_transform
        # A moving average of the weights is evaluated and saved. The frozen CLIP is shared, not copied.
        self.eval_model = copy.deepcopy(self.model, {id(self.model.clip): self.model.clip}).requires_grad_(False)
        self.text_features = {}  # CLIP is frozen, so every caption is encoded only once

    @torch.no_grad()
    def after_step(self):
        decay = min(self.opt.ema_decay, (1 + self.iteration) / (10 + self.iteration))
        for average, parameter in zip(self.eval_model.parameters(), self.model.parameters()):
            if parameter.requires_grad:
                average.lerp_(parameter, 1 - decay)

    def encode_texts(self, texts):
        new = list({text for text in texts if text not in self.text_features})
        if new:
            self.text_features.update(zip(new, self.model.encode_text(new)))
        return torch.stack([self.text_features[text] for text in texts])

    def losses(self, model, batch):
        texts, motions, lengths = batch
        with torch.no_grad():
            codes = self.kcq.encode(motions.to(self.opt.device))
        text, lengths = self.encode_texts(texts), lengths.to(self.opt.device) // UNIT_LENGTH
        # Encoding is the slow part, so each motion is used with several masks and noises.
        repeats = self.opt.masks_per_motion if model.training else 1
        with torch.autocast(self.opt.device.split(':')[0], torch.bfloat16):
            loss, accuracy = model(codes.repeat(repeats, 1), text.repeat(repeats, 1), lengths.repeat(repeats))
        return {'loss': loss, 'accuracy': accuracy}

    def predict(self, texts, motions, lengths):
        codes = self.eval_model.generate(texts, lengths.to(self.opt.device) // UNIT_LENGTH,
                                         cond_scale=self.info.cond_scale)
        return self.kcq.decode(codes)

    def checkpoint(self):
        return {'config': self.config, 'kcq_name': self.opt.kcq_name,
                'model': self.eval_model.state_dict_without_clip(), 'epoch': self.epoch}
