import torch
import torch.nn as nn
from models.vq.resnet import Resnet1D


class Encoder6(nn.Module):
    def __init__(self,
                 input_emb_width=3,
                 output_emb_width=512,
                 down_t=2,
                 stride_t=2,
                 width=512,
                 depth=3,
                 dilation_growth_rate=3,
                 activation='relu',
                 norm=None):
        super().__init__()

        blocks = []
        filter_t, pad_t = stride_t * 2, stride_t // 2
        # blocks.append(nn.Conv1d(input_emb_width, width, 3, 1, 1))
        # blocks.append(nn.ReLU())
        #
        # for i in range(down_t):
        #     input_dim = width
        #     block = nn.Sequential(
        #         nn.Conv1d(input_dim, width, filter_t, stride_t, pad_t),
        #         Resnet1D(width, depth, dilation_growth_rate, activation=activation, norm=norm),
        #     )
        #     blocks.append(block)
        # blocks.append(nn.Conv1d(width, output_emb_width, 3, 1, 1))
        # self.model = nn.Sequential(*blocks)



        self.conv_layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(input_emb_width, width, 3, 1, 1),
                nn.ReLU()
            ) for _ in range(5)
        ])

        self.linear_layers = nn.ModuleList([
            nn.Linear(width, 263) for _ in range(5)
        ])

        self.iv_linear_layers = nn.ModuleList([
            nn.Linear(263, width) for _ in range(5)
        ])

        self.iiv_linear_layers = nn.ModuleList([
            nn.Linear(width, 263) for _ in range(5)
        ])

        self.linear_layers2 = nn.Linear(263, width)

        self.maskIndex = self.index()
        self.mask_lists = []
        # print(maskIndex[0])
        for i in range(5):
            mask = [0]*263
            for index in self.maskIndex[i]:
                mask[index] = 1
            self.mask_lists.append(mask)

        self.count = [0] * 264
        for i in range(5):
            for j in self.maskIndex[i]:
                self.count[j] += 1

        # Define mask lists for each MaskLayer
        # self.mask_lists = [
        #     [1] * 263,  # Example mask for the first layer
        #     [1] * 263,  # Example mask for the second layer
        #     [1] * 263,  # Example mask for the third layer
        #     [1] * 263,  # Example mask for the fourth layer
        #     [1] * 263  # Example mask for the fifth layer
        # ]

        self.mask_layers = nn.ModuleList([MaskLayer(263, self.mask_lists[i]) for i in range(5)])

        self.combination_mask_lists = [
            [1] * 263,  # Example mask for the first combination layer
            [1] * 263  # Example mask for the second combination layer
        ]

        # self.combination_mask_layers = nn.ModuleList([MaskLayer(264, self.combination_mask_lists[i]) for i in range(2)])

        self.downsample_layers = nn.ModuleList([
            nn.Sequential(
            nn.Conv1d(width, width, filter_t, stride_t,pad_t),
            Resnet1D(width, depth, dilation_growth_rate, activation=activation, norm=norm)
            )
        for i in range(5)
        ])

        # self.downsample_layers2 = nn.ModuleList([
        #     nn.Sequential(
        #     nn.Conv1d(263, 263, filter_t, stride_t,pad_t),
        #     Resnet1D(263, depth, dilation_growth_rate, activation=activation, norm=norm)
        #     )
        # for i in range(2)
        # ])

        self.downsample_layers3 = nn.Sequential(
            nn.Conv1d(width, width, filter_t, stride_t,pad_t),
            Resnet1D(width, depth, dilation_growth_rate, activation=activation, norm=norm)
            )
        self.outlayer=nn.Conv1d(width, output_emb_width, 3, 1, 1)

    def forward(self, x):
        batch_size, input_channels, sequence_length = x.shape

        conv_outputs = [self.conv_layers[i](x) for i in range(5)] #(batch_size, 512, sequence_length)


        masked_outputs = []
        for i in range(5):
            linear_output = self.linear_layers[i](conv_outputs[i].permute(0, 2, 1)).permute(0, 2, 1)
            masked_output = self.mask_layers[i](linear_output)
            masked_output=  self.iv_linear_layers[i](masked_output.permute(0, 2, 1)).permute(0, 2, 1)
            masked_output=self.downsample_layers[i](masked_output)
            masked_output=self.iiv_linear_layers[i](masked_output.permute(0, 2, 1)).permute(0, 2, 1)
            masked_outputs.append(masked_output)

        res = torch.zeros(masked_outputs[0].shape).to('cuda:0')
        for i in range(5):
            for j in self.maskIndex[i]:
                res[:, j, :] += masked_outputs[i][:, j, :]
        res /=self.count[i]
        res= self.linear_layers2(res.permute(0, 2, 1)).permute(0, 2, 1)
        # for i in range(2):
        #     masked_output=self.combination_mask_layers[i](masked_outputs[i])
        #     masked_output = self.downsample_layers2[i](masked_output)
        #     res.append(masked_output)

        out = self.downsample_layers3(res)
        out=self.outlayer(out)
        #return self.model(x)
        return out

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

                    start_idx2 = 67 + (index - 1) * 6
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


    def index(self):
        t2m_kinematic_chain = [
            [0, 2, 5, 8, 11],  # 右腿
            [0, 1, 4, 7, 10],  # 左腿
            [0, 3, 6, 9, 12, 15],  # 脊柱
            [9, 14, 17, 19, 21],  # 右手
            [9, 13, 16, 18, 20]  # 左手
        ]

        first_four = [0,1,2,3]
        last_four= [259,260,261,262]
        list = []

        for i in range(5):
            tmp=[]
            chain = t2m_kinematic_chain[i]
            if i<=2:
                tmp.extend(first_four)
                for j in range(len(chain)):
                    tmp.extend(self.joint_index(chain[j]))
                if i<=1:
                    tmp.extend(last_four)
                list.append(tmp)
            else:
                for j in range(len(chain)):
                    tmp.extend(self.joint_index(chain[j]))
                list.append(tmp)
        return list

    def joint_index(self, index):
        if index == 0 :
            start_idx3 = 193 + index * 3
            end_idx3 = start_idx3 + 3
            return list(range(start_idx3,end_idx3))
        else:
            start_idx1 = 4 + (index - 1) * 3
            end_idx1 = start_idx1 + 3
            list1=list(range(start_idx1,end_idx1))

            start_idx2 = 67 + (index - 1) * 6
            end_idx2 = start_idx2 + 6
            list2 = list(range(start_idx2,end_idx2))

            start_idx3 = 193 + index * 3
            end_idx3 = start_idx3 + 3
            list3 = list(range(start_idx3,end_idx3))

            return list1+list2+list3

class MaskLayer(nn.Module):
    def __init__(self, emb_width, mask_list):
        super().__init__()
        self.emb_width = emb_width
        self.mask_list = mask_list

    def forward(self, x):
        mask = self.create_mask(x)
        return x * mask

    def create_mask(self, x):
        batch_size, emb_width, seq_len = x.shape
        mask = torch.tensor(self.mask_list).unsqueeze(0).unsqueeze(2).expand(batch_size, -1, seq_len).to(x.device)
        return mask

class Decoder6(nn.Module):
    def __init__(self,
                 input_emb_width=3,
                 output_emb_width=512,
                 down_t=2,
                 stride_t=2,
                 width=512,
                 depth=3,
                 dilation_growth_rate=3,
                 activation='relu',
                 norm=None):
        super().__init__()
        blocks = []

        blocks.append(nn.Conv1d(output_emb_width, width, 3, 1, 1))
        blocks.append(nn.ReLU())
        for i in range(down_t):
            out_dim = width
            block = nn.Sequential(
                Resnet1D(width, depth, dilation_growth_rate, reverse_dilation=True, activation=activation, norm=norm),
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.Conv1d(width, out_dim, 3, 1, 1)
            )
            blocks.append(block)
        blocks.append(nn.Conv1d(width, width, 3, 1, 1))
        blocks.append(nn.ReLU())
        blocks.append(nn.Conv1d(width, input_emb_width, 3, 1, 1))
        self.model = nn.Sequential(*blocks)

    def forward(self, x):
        x = self.model(x)
        return x.permute(0, 2, 1)

#
# batch_size = 32
# input_emb_width = 263
# output_emb_width = 512
# sequence_length = 196
#
# model = Encoder5(input_emb_width=input_emb_width, output_emb_width=output_emb_width)
# input_tensor = torch.randn(batch_size, input_emb_width, sequence_length)
# output_tensor = model(input_tensor)
# print(output_tensor.shape)