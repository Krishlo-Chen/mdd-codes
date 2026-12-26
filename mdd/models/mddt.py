"""Masked Deconstructed Diffusion Transformer (MDDT): predicts motion codes from text."""
import math

import clip
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.categorical import Categorical

CLIP_DIM = 512


def lengths_to_mask(lengths, max_length):
    return torch.arange(max_length, device=lengths.device)[None] < lengths[:, None]


def mask_ratio(progress):
    """Cosine schedule: everything is masked at 0, nothing at 1."""
    return torch.cos(progress * math.pi / 2)


def random_subset(mask, prob):
    return torch.bernoulli(mask.float() * prob).bool()


def keep_top(logits, ratio):
    """Keep the top share of the logits and set the others to -inf."""
    values, indices = logits.topk(math.ceil(ratio * logits.shape[-1]), dim=-1)
    return torch.full_like(logits, float('-inf')).scatter(-1, indices, values)


class PositionalEncoding(nn.Module):
    def __init__(self, dim, dropout, max_length=5000):
        super().__init__()
        position = torch.arange(max_length).float().unsqueeze(1)
        frequency = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        table = torch.zeros(max_length, 1, dim)
        table[:, 0, 0::2] = torch.sin(position * frequency)
        table[:, 0, 1::2] = torch.cos(position * frequency)
        self.register_buffer('table', table, persistent=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(x + self.table[:len(x)])


class MDDT(nn.Module):
    def __init__(self, num_codes=512, code_dim=512, latent_dim=384, ff_size=1024, num_layers=8, num_heads=6,
                 dropout=0.2, cond_drop_prob=0.1, diffusion_steps=10):
        super().__init__()
        self.num_codes = num_codes
        self.diffusion_steps = diffusion_steps
        self.mask_id, self.pad_id = num_codes, num_codes + 1
        self.cond_drop_prob = cond_drop_prob

        self.code_embedding = nn.Embedding(num_codes + 2, code_dim)
        self.code_proj = nn.Linear(code_dim, latent_dim)
        self.text_proj = nn.Linear(CLIP_DIM, latent_dim)
        self.position = PositionalEncoding(latent_dim, dropout)
        layer = nn.TransformerEncoderLayer(latent_dim, num_heads, ff_size, dropout, activation='gelu')
        self.transformer = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(latent_dim, latent_dim), nn.GELU(),
                                  nn.LayerNorm(latent_dim, eps=1e-12), nn.Linear(latent_dim, num_codes))
        self.init_weights()
        self.clip = clip.load('ViT-B/32', device='cpu', jit=False)[0].eval().requires_grad_(False)

    def init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                nn.init.zeros_(module.bias)
        # The diffusion schedule assumes features of unit variance. CLIP features have a norm of about 10.
        nn.init.normal_(self.code_embedding.weight)
        nn.init.normal_(self.code_proj.weight, std=self.code_proj.in_features ** -0.5)
        nn.init.normal_(self.text_proj.weight, std=0.1)

    def state_dict_without_clip(self):
        return {k: v for k, v in self.state_dict().items() if not k.startswith('clip.')}

    @torch.no_grad()
    def encode_text(self, texts):
        tokens = clip.tokenize(texts, truncate=True).to(self.text_proj.weight.device)
        return self.clip.encode_text(tokens).float()

    def predict(self, codes, text, padding, step=None):
        """Predict the clean codes from masked codes.

        codes: (B, T), text: (B, 512), padding: (B, T) with True at padded positions.
        step: (B,) diffusion steps of the noise to add, for training only.
        Returns logits of shape (B, T, num_codes).
        """
        x = self.position(self.code_proj(self.code_embedding(codes).transpose(0, 1)))
        x = torch.cat([self.text_proj(text)[None], x])  # (1 + T, B, D)

        if step is not None:
            # Deconstructed diffusion: the signal weight falls linearly with the step.
            noise_level = (step / self.diffusion_steps)[None, :, None]
            x = (1 - noise_level).sqrt() * x + noise_level.sqrt() * torch.randn_like(x)

        padding = F.pad(padding, (1, 0), value=False)  # the text is never padding
        x = self.transformer(x, src_key_padding_mask=padding)[1:]
        return self.head(x).transpose(0, 1)

    def forward(self, codes, text, lengths):
        """Loss and accuracy on the masked codes.

        codes: (B, T), text: (B, 512) from encode_text, lengths: (B,) in codes.
        """
        valid = lengths_to_mask(lengths, codes.shape[1])

        # Choose the codes to mask.
        ratio = mask_ratio(torch.rand(len(codes), device=codes.device))
        num_masked = (codes.shape[1] * ratio).round().clamp(min=1)
        order = torch.rand(codes.shape, device=codes.device).argsort(dim=-1)
        masked = (order < num_masked[:, None]) & valid

        # As in BERT, 10% of them become a random code, most others the mask token, and a few stay.
        randomized = random_subset(masked, 0.1)
        inputs = torch.where(randomized, torch.randint_like(codes, self.num_codes), codes)
        inputs = inputs.masked_fill(random_subset(masked & ~randomized, 0.88), self.mask_id)
        inputs = inputs.masked_fill(~valid, self.pad_id)

        step = None
        if self.training:
            # Classifier-free guidance: drop the text now and then.
            dropped = torch.bernoulli(torch.full((len(text), 1), self.cond_drop_prob, device=text.device))
            text = text * (1 - dropped)
            # Step t has the loss weight 1 - t / T. Sampling t with this probability has the same effect,
            # and spends less time on steps that are mostly noise.
            weight = 1 - torch.arange(self.diffusion_steps, device=codes.device) / self.diffusion_steps
            step = torch.multinomial(weight, len(codes), replacement=True)

        logits = self.predict(inputs, text, ~valid, step)
        loss = F.cross_entropy(logits[masked].float(), codes[masked])
        accuracy = (logits[masked].argmax(-1) == codes[masked]).float().mean()
        return loss, accuracy

    @torch.no_grad()
    def generate(self, texts, lengths, num_steps=10, cond_scale=4., temperature=1., top_ratio=0.1):
        """Generate codes from text. lengths are in codes, and padded positions are returned as -1."""
        was_training = self.training
        self.eval()
        text = self.encode_text(texts)
        padding = ~lengths_to_mask(lengths, int(lengths.max()))
        codes = torch.full(padding.shape, self.mask_id, device=lengths.device).masked_fill(padding, self.pad_id)
        scores = torch.zeros(padding.shape, device=lengths.device).masked_fill(padding, 1e5)

        for progress in torch.linspace(0, 1, num_steps, device=lengths.device):
            # Mask the codes with the lowest confidence again.
            num_masked = torch.round(mask_ratio(progress) * lengths).clamp(min=1)
            masked = scores.argsort(dim=1).argsort(dim=1) < num_masked[:, None]
            codes = codes.masked_fill(masked, self.mask_id)

            logits = self.predict(codes, text, padding)
            if cond_scale != 1:
                unconditional = self.predict(codes, torch.zeros_like(text), padding)
                logits = unconditional + (logits - unconditional) * cond_scale

            probs = F.softmax(keep_top(logits, top_ratio) / temperature, dim=-1)
            sampled = Categorical(probs).sample()
            codes = torch.where(masked, sampled, codes)
            scores = logits.softmax(-1).gather(2, sampled[..., None]).squeeze(-1)
            scores = scores.masked_fill(~masked, 1e5)  # accepted codes stay

        self.train(was_training)
        return codes.masked_fill(padding, -1)
