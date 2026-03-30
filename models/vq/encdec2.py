import torch
import torch.nn as nn
from torch.nn import TransformerEncoderLayer, TransformerEncoder

from models.vq.resnet import Resnet1D
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=0.1)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)

class MyEncoder(nn.Module):
    def __init__(self,
                 input_emb_width=3,
                 output_emb_width=512,
                 nhid=512,
                 nlayers=3,
                 nhead=8,
                 ):
        super(MyEncoder, self).__init__()
        self.model_type = 'Transformer'
        self.pos_encoder = PositionalEncoding(nhid)
        encoder_layers = TransformerEncoderLayer(nhid, nhead, nhid)
        self.transformer_encoder = TransformerEncoder(encoder_layers, nlayers)
        self.input_proj = nn.Linear(input_emb_width, nhid)
        self.output_proj = nn.Linear(nhid, output_emb_width)
        self.conv_downsample = nn.Conv1d(nhid, nhid, kernel_size=4, stride=4)  # Downsample by a factor of 4
        self.nhid = nhid

    def forward(self, x):
        src = x.permute(2, 0, 1)  # (batch_size, dim, seq_len) -> (seq_len, batch_size, dim)
        src = self.input_proj(src)  # (seq_len, batch_size, dim) -> (seq_len, batch_size, nhid)
        src = self.pos_encoder(src)
        output = self.transformer_encoder(src)
        output = self.output_proj(output)
        output = output.permute(1, 2, 0)  # (seq_len, batch_size, nhid) -> (batch_size, nhid, seq_len)
        output = self.conv_downsample(output)  # Downsample along the sequence length
        return output


class MyDecoder(nn.Module):
    def __init__(self,
                 input_emb_width=263,
                 output_emb_width=512,
                 nhid=512,
                 nlayers=3,
                 nhead=8
                 ):
        super(MyDecoder, self).__init__()
        self.model_type = 'Transformer'
        decoder_layers = TransformerEncoderLayer(nhid, nhead, nhid)
        self.transformer_decoder = TransformerEncoder(decoder_layers, nlayers)
        self.input_proj = nn.Linear(output_emb_width, nhid)
        self.output_proj = nn.Linear(nhid, input_emb_width)
        self.conv_upsample = nn.ConvTranspose1d(nhid, nhid, kernel_size=4, stride=4)  # Upsample by a factor of 4
        self.nhid = nhid

    def forward(self, x):
        src = x.permute(2, 0, 1)  # (batch_size, 512, seq_len) -> (seq_len, batch_size, 512)
        src = self.input_proj(src)  # (seq_len, batch_size, 512) -> (seq_len, batch_size, nhid)
        output = self.transformer_decoder(src)
        output = output.permute(1, 2, 0)  # (seq_len, batch_size, nhid) -> (batch_size, nhid, seq_len)
        output = self.conv_upsample(output)  # (batch_size, nhid, seq_len) -> (batch_size, nhid, 4*seq_len)
        output = self.output_proj(
            output.permute(2, 0, 1))  # (batch_size, nhid, 4*seq_len) -> (4*seq_len, batch_size, input_emb_width)
        return output.permute(1, 0,
                              2)  # (4*seq_len, batch_size, input_emb_width) -> (batch_size, input_emb_width, 4*seq_len)