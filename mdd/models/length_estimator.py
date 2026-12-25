"""Predicts the motion length from the text, using the pretrained estimator of MoMask."""
import torch.nn as nn


class LengthEstimator(nn.Module):
    def __init__(self, dim_text=512, num_lengths=50):
        super().__init__()

        def block(dim_in, dim_out):
            return [nn.Linear(dim_in, dim_out), nn.LayerNorm(dim_out), nn.LeakyReLU(0.2)]

        self.output = nn.Sequential(*block(dim_text, 512), nn.Dropout(0.2), *block(512, 256), nn.Dropout(0.2),
                                    *block(256, 128), nn.Linear(128, num_lengths))

    def forward(self, text):
        return self.output(text)
