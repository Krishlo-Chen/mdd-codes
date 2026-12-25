"""Training loops of KCQ and MDDT."""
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
    """Shared loop: train, validate, evaluate, and keep the latest and the best checkpoint."""

    def __init__(self, model, opt, run_dir, device, weight_decay):
        self.model, self.opt, self.run_dir, self.device = model.to(device), opt, run_dir, device
        self.info = DATASETS[opt.dataset]
        parameters = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = AdamW(parameters, lr=opt.lr, betas=(0.9, 0.99), weight_decay=weight_decay)
        self.scheduler = LambdaLR(self.optimizer, self.lr_factor)
        self.writer = SummaryWriter(pjoin(run_dir, 'log'))
        self.epoch = self.iteration = 0
        self.best_fid = float('inf')

    def lr_factor(self, iteration):
        """Linear warm-up, then a tenfold drop at each milestone."""
        warm_up = min(1, (iteration + 1) / self.opt.warm_up)
        return warm_up * 0.1 ** sum(iteration >= m for m in self.opt.milestones)

    # Each model defines the following four methods.
    def losses(self, batch):
        """Yields dictionaries of losses. Each one becomes an optimizer step."""
        raise NotImplementedError

    def predict(self, texts, motions, lengths):
        raise NotImplementedError

    def model_state(self):
        raise NotImplementedError

    def inv_transform(self, motion):
        raise NotImplementedError

    def save(self, name):
        torch.save({**self.model_state(), 'epoch': self.epoch, 'iteration': self.iteration,
                    'best_fid': self.best_fid, 'optimizer': self.optimizer.state_dict(),
                    'scheduler': self.scheduler.state_dict()}, pjoin(self.run_dir, f'{name}.pt'))

    def resume(self):
        checkpoint = torch.load(pjoin(self.run_dir, 'latest.pt'), map_location=self.device)
        self.model.load_state_dict(checkpoint['model'], strict=False)
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.scheduler.load_state_dict(checkpoint['scheduler'])
        self.epoch, self.iteration = checkpoint['epoch'], checkpoint['iteration']
        self.best_fid = checkpoint['best_fid']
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
            self.validate(val_loader)
            self.model.eval()
            result = evaluate(eval_loader, evaluator, self.predict)
            self.log('Eval', result, self.epoch)
            if result['FID'] < self.best_fid:
                self.best_fid = result['FID']
                self.save('best_fid')
            self.save('latest')
            if self.epoch % self.opt.sample_every == 0:
                self.save_samples(eval_loader)

    def train_epoch(self, loader):
        self.model.train()
        totals, start = defaultdict(float), time.time()
        for batch in loader:
            for losses in self.losses(batch):
                self.optimizer.zero_grad()
                losses['loss'].backward()
                self.optimizer.step()
                self.scheduler.step()
                self.iteration += 1
                for key, value in losses.items():
                    totals[key] += value.detach() / self.opt.log_every
                if self.iteration % self.opt.log_every == 0:
                    totals['lr'] = self.optimizer.param_groups[0]['lr']
                    self.log('Train', totals, self.iteration)
                    totals = defaultdict(float)
        print(f'Epoch {self.epoch + 1} of {self.opt.epochs} took {(time.time() - start) / 60:.1f} min')

    @torch.no_grad()
    def validate(self, loader):
        self.model.eval()
        totals = defaultdict(list)
        for batch in loader:
            for key, value in next(self.losses(batch)).items():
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
    def __init__(self, model, opt, run_dir, device, mean, std):
        super().__init__(model, opt, run_dir, device, weight_decay=0)
        self.mean, self.std = mean, std

    def losses(self, motions):
        motions = motions.to(self.device).float()
        predictions, _, commit, perplexity = self.model(motions)
        reconstruction = F.smooth_l1_loss(predictions, motions)
        joints = slice(4, 4 + (self.info.num_joints - 1) * 3)
        position = F.smooth_l1_loss(predictions[..., joints], motions[..., joints])
        loss = reconstruction + self.opt.position_weight * position + self.opt.commit_weight * commit
        yield {'loss': loss, 'reconstruction': reconstruction, 'position': position, 'commit': commit,
               'perplexity': perplexity}

    def predict(self, texts, motions, lengths):
        return self.model(motions.to(self.device).float())[0]

    def inv_transform(self, motion):
        return motion * self.std + self.mean

    def model_state(self):
        return {'config': {'dataset': self.opt.dataset, 'num_codes': self.opt.num_codes,
                           'code_dim': self.opt.code_dim, 'width': self.opt.width},
                'model': self.model.state_dict(),
                'mean': torch.from_numpy(self.mean), 'std': torch.from_numpy(self.std)}


class MDDTTrainer(Trainer):
    def __init__(self, model, opt, run_dir, device, config, kcq, inv_transform):
        super().__init__(model, opt, run_dir, device, weight_decay=1e-5)
        self.config, self.kcq, self.inv_transform = config, kcq.eval(), inv_transform

    def losses(self, batch):
        """Every batch is trained at all diffusion steps, one optimizer step each."""
        texts, motions, lengths = batch
        with torch.no_grad():
            codes = self.kcq.encode(motions.to(self.device).float())
        text = self.model.encode_text(texts)
        lengths = lengths.to(self.device) // UNIT_LENGTH
        for step in range(self.opt.num_steps):
            loss, accuracy = self.model(codes, text, lengths, step, self.opt.num_steps)
            yield {'loss': loss, 'accuracy': accuracy}

    def predict(self, texts, motions, lengths):
        codes = self.model.generate(texts, lengths.to(self.device) // UNIT_LENGTH, self.opt.num_steps,
                                    self.info.cond_scale)
        return self.kcq.decode(codes)

    def model_state(self):
        return {'config': self.config, 'kcq_name': self.opt.kcq_name,
                'model': self.model.state_dict_without_clip()}
