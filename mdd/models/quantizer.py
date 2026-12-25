"""Vector quantizer with an EMA codebook that replaces unused codes."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Quantizer(nn.Module):
    def __init__(self, num_codes=512, code_dim=512, decay=0.99):
        super().__init__()
        self.num_codes = num_codes
        self.code_dim = code_dim
        self.decay = decay
        self.register_buffer('codebook', torch.zeros(num_codes, code_dim))
        # Running sum and count of the features assigned to each code. All zero until the first batch.
        self.register_buffer('code_sum', torch.zeros(num_codes, code_dim))
        self.register_buffer('code_count', torch.zeros(num_codes))

    def sample_features(self, x):
        """Take num_codes features, repeating them with a little noise if the batch is too small."""
        if len(x) < self.num_codes:
            x = x.repeat((self.num_codes + len(x) - 1) // len(x), 1)
            x = x + torch.randn_like(x) * 0.01 / self.code_dim ** 0.5
        return x[:self.num_codes]

    def nearest(self, x, temperature=0.):
        """Index of the closest code. With a temperature, sample close codes during training."""
        distance = (x ** 2).sum(-1, keepdim=True) - 2 * x @ self.codebook.t() + (self.codebook ** 2).sum(-1)
        scores = -distance
        if self.training and temperature > 0:
            uniform = torch.zeros_like(scores).uniform_(0, 1)
            gumbel = -torch.log((-torch.log(uniform.clamp(min=1e-20))).clamp(min=1e-20))
            scores = scores / temperature + gumbel
        return scores.argmax(dim=-1)

    @torch.no_grad()
    def update_codebook(self, x, one_hot):
        self.code_sum = self.decay * self.code_sum + (1 - self.decay) * (one_hot.t() @ x)
        self.code_count = self.decay * self.code_count + (1 - self.decay) * one_hot.sum(0)
        used = (self.code_count >= 1).float().unsqueeze(1)
        self.codebook = used * self.code_sum / self.code_count.unsqueeze(1) + (1 - used) * self.sample_features(x)

    def lookup(self, codes):
        return F.embedding(codes, self.codebook)

    def forward(self, x, temperature=0.):
        """x: (B, C, T). Returns quantized features, codes (B, T), commitment loss and perplexity."""
        batch, _, length = x.shape
        x = x.transpose(1, 2).reshape(-1, self.code_dim)

        if self.training and not self.code_count.any():
            self.codebook = self.sample_features(x.detach()).clone()
            self.code_sum = self.codebook.clone()
            self.code_count = torch.ones_like(self.code_count)

        codes = self.nearest(x, temperature)
        quantized = self.lookup(codes)
        one_hot = F.one_hot(codes, self.num_codes).to(x.dtype)
        if self.training:
            self.update_codebook(x.detach(), one_hot)

        usage = one_hot.mean(0)
        perplexity = torch.exp(-(usage * torch.log(usage + 1e-7)).sum())
        commit_loss = F.mse_loss(x, quantized.detach())
        quantized = x + (quantized - x).detach()  # straight-through gradient
        return (quantized.view(batch, length, -1).transpose(1, 2).contiguous(), codes.view(batch, length),
                commit_loss, perplexity)
