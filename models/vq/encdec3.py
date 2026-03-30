import torch
import torch.nn as nn
from torch.nn import TransformerEncoderLayer, TransformerEncoder, MultiheadAttention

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
        self.pos_encoder = nn.ModuleList([PositionalEncoding(nhid) for i in range(5)])
        encoder_layer = TransformerEncoderLayer(nhid, nhead, nhid)

        self.transformer_encoder1 = nn.ModuleList([TransformerEncoder(encoder_layer, 1) for _ in range(5)])
        self.transformer_encoder2 = nn.ModuleList([TransformerEncoder(encoder_layer, 1) for _ in range(2)])
        self.transformer_encoder3 = TransformerEncoder(encoder_layer, 1)

        self.linear_layer1=nn.Linear(512*2, 512)
        self.linear_layer2 =nn.Linear(512*3, 512)
        self.linear_layer3 =nn.Linear(512*2, 512)
        self.input_projs = nn.ModuleList([nn.Linear(59, nhid), nn.Linear(59, nhid),nn.Linear(71, nhid),nn.Linear(68, nhid),nn.Linear(68, nhid)])
        self.output_proj = nn.Linear(nhid, output_emb_width)
        self.conv_downsample = nn.Conv1d(nhid, nhid, kernel_size=4, stride=4)  # Downsample by a factor of 4
        self.nhid = nhid


    def forward(self, x):


        chainlist=self.split(x) # (batch_size, dim, seq_len) -> (seq_len, batch_size, dim)


        for i in range(5):

            chainlist[i] = self.input_projs[i](chainlist[i])
            chainlist[i] = self.pos_encoder[i](chainlist[i])# (seq_len, batch_size, dim) -> (seq_len, batch_size, nhid)
            chainlist[i] = self.transformer_encoder1[i](chainlist[i])
        lowerbody = torch.cat((chainlist[0], chainlist[1]), dim=2)
        lowerbody = self.linear_layer1(lowerbody)
        lowerbody = self.transformer_encoder2[0](lowerbody)

        upperbody = torch.cat((chainlist[2], chainlist[3],chainlist[4]), dim=2)
        upperbody = self.linear_layer2(upperbody)
        upperbody = self.transformer_encoder2[1](upperbody)

        body = torch.cat((lowerbody, upperbody), dim=2)
        body = self.linear_layer3(body)
        output = self.output_proj(body)
        output = output.permute(1, 2, 0)
        output = self.conv_downsample(output)
        # print(output.shape)
        return output

    def split(self,x):

        t2m_kinematic_chain = [
            [0, 2, 5, 8, 11],  # 右腿
            [0, 1, 4, 7, 10],  # 左腿
            [0, 3, 6, 9, 12, 15],  # 脊柱
            [9, 14, 17, 19, 21],  # 右手
            [9, 13, 16, 18, 20]  # 左手
        ]

        first_four = x[:, :4, :]

        list = []

        for group in t2m_kinematic_chain:
            stacked = first_four
            for index in group:
                if index == 0:
                    start_idx3 = 193 + index * 3
                    end_idx3 = start_idx3 + 3
                    slice_tensor3 = x[:, start_idx3:end_idx3, :]

                    stacked = torch.cat((stacked, slice_tensor3), dim=1)
                else:
                    start_idx1 = 4 + (index - 1) * 3
                    end_idx1 = start_idx1 + 3
                    slice_tensor1 = x[:, start_idx1:end_idx1, :]

                    start_idx2 = 67 + (index - 1) * 3
                    end_idx2 = start_idx2 + 6
                    slice_tensor2 = x[:, start_idx2:end_idx2, :]

                    start_idx3 = 193 + index * 3
                    end_idx3 = start_idx3 + 3
                    slice_tensor3 = x[:, start_idx3:end_idx3, :]

                    stacked = torch.cat((stacked, slice_tensor1, slice_tensor2, slice_tensor3), dim=1)
            last_four = x[:, 259:, :]
            stacked = torch.cat((stacked, last_four), dim=1)
            stacked= stacked.permute(2, 0, 1)  # (batch_size, dim, seq_len) -> (seq_len, batch_size, dim)
            # print(stacked.shape)
            list.append(stacked)

        return list


src = torch.rand((196, 32, 263))
# encode = MyEncoder(263,512,512,3,8)
encode=TransformerEncoderLayer(263, 8, 512)
encode(src)





''''''
class BodyPartAttentionLayer(nn.Module):
    def __init__(self, d_model, nhead, part_indices):
        super(BodyPartAttentionLayer, self).__init__()
        self.part_indices = part_indices
        self.attn_layers = nn.ModuleDict(
            {f"part_{i}": MultiheadAttention(d_model, nhead) for i in range(len(part_indices))})

    def forward(self, x):
        attn_outputs = []
        for i, indices in enumerate(self.part_indices):
            part_input = x[:, :, indices]
            attn_output, _ = self.attn_layers[f"part_{i}"](part_input, part_input, part_input)
            attn_outputs.append(attn_output)
        return torch.cat(attn_outputs, dim=2)


def split_input_data(src, joint_num):
    root_rot_velocity = src[:, :, 0:1]  # (batch_size, seq_len, 1)
    root_linear_velocity = src[:, :, 1:3]  # (batch_size, seq_len, 2)
    root_y = src[:, :, 3:4]  # (batch_size, seq_len, 1)

    ric_start = 4
    ric_end = ric_start + (joint_num - 1) * 3
    ric_data = src[:, :, ric_start:ric_end]  # (batch_size, seq_len, (joint_num - 1) * 3)

    rot_start = ric_end
    rot_end = rot_start + (joint_num - 1) * 6
    rot_data = src[:, :, rot_start:rot_end]  # (batch_size, seq_len, (joint_num - 1) * 6)

    local_vel_start = rot_end
    local_vel_end = local_vel_start + joint_num * 3
    local_velocity = src[:, :, local_vel_start:local_vel_end]  # (batch_size, seq_len, joint_num * 3)

    foot_contact = src[:, :, local_vel_end:]  # (batch_size, seq_len, 4)

    return root_rot_velocity, root_linear_velocity, root_y, ric_data, rot_data, local_velocity, foot_contact


class TransformerEncoderModel(nn.Module):
    def __init__(self, input_emb_width=263, output_emb_width=512, nhead=8, nhid=512, nlayers=3, joint_num=22):
        super(TransformerEncoderModel, self).__init__()
        self.model_type = 'Transformer'
        self.pos_encoder = PositionalEncoding(nhid)

        # t2m_kinematic_chain
        t2m_kinematic_chain = [
            [0, 2, 5, 8, 11],  # 右腿
            [0, 1, 4, 7, 10],  # 左腿
            [0, 3, 6, 9, 12, 15],  # 脊柱
            [9, 14, 17, 19, 21],  # 右手
            [9, 13, 16, 18, 20]  # 左手
        ]

        # Adjust part_indices based on the t2m_kinematic_chain
        part_attention_layers = [
            t2m_kinematic_chain,  # 第一层，各肢干单独计算
            [[0, 1], [2, 3, 4]],  # 第二层，右腿和左腿、脊柱和双手分别计算
            [[0, 1, 2, 3, 4]]  # 第三层，全身计算
        ]

        self.body_part_attention_layers = nn.ModuleList([
            BodyPartAttentionLayer(nhid, nhead, indices) for indices in part_attention_layers
        ])

        self.input_proj = nn.Linear(input_emb_width, nhid)
        self.output_proj = nn.Linear(nhid, output_emb_width)
        self.conv_downsample = nn.Conv1d(nhid, nhid, kernel_size=4, stride=4)  # Downsample by a factor of 4
        self.joint_num = joint_num

    def forward(self, src):
        root_rot_velocity, root_linear_velocity, root_y, ric_data, rot_data, local_velocity, foot_contact = split_input_data(
            src, self.joint_num)

        # Concatenate all inputs along the feature dimension
        inputs = torch.cat([
            root_rot_velocity, root_linear_velocity, root_y, ric_data, rot_data, local_velocity, foot_contact
        ], dim=2)

        inputs = inputs.permute(1, 0,
                                2)  # (batch_size, seq_len, input_emb_width) -> (seq_len, batch_size, input_emb_width)
        inputs = self.input_proj(inputs)  # (seq_len, batch_size, input_emb_width) -> (seq_len, batch_size, nhid)
        inputs = self.pos_encoder(inputs)

        for attn_layer in self.body_part_attention_layers:
            inputs = attn_layer(inputs)

        output = inputs.permute(1, 2, 0)  # (seq_len, batch_size, nhid) -> (batch_size, nhid, seq_len)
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

        encoder_layer = TransformerEncoderLayer(nhid, nhead, nhid)
        self.transformer_encoder1 = nn.ModuleList([TransformerEncoder(encoder_layer, 1) for _ in range(5)])
        self.transformer_encoder2 = nn.ModuleList([TransformerEncoder(encoder_layer, 1) for _ in range(2)])
        self.transformer_encoder3 = TransformerEncoder(encoder_layer, 1)


        self.linear_layer1 = nn.Linear(512 * 2, 512)
        self.linear_layer2 = nn.Linear(512 * 3, 512)
        self.linear_layer3 = nn.Linear(512 * 2, 512)
        self.input_projs = nn.ModuleList(
            [nn.Linear(59, nhid), nn.Linear(59, nhid), nn.Linear(71, nhid), nn.Linear(68, nhid), nn.Linear(68, nhid)])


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



