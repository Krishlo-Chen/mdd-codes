import numpy as np
import torch

from utils.motion_process import recover_from_ric

# 加载.npy文件
data = np.load('./dataset/HumanML3D/new_joint_vecs/000000.npy')

# 打印数据的维度
print(data.shape)
joint = recover_from_ric(torch.from_numpy(data).float(), 22).numpy()

print(joint.shape)
# 加载.npy文件
data = np.load('./dataset/HumanML3D/new_joints/000000.npy')

# 打印数据的维度
print(data.shape)

# 加载.npy文件
data = np.load('./dataset/HumanML3D/new_joint_vecs/000001.npy')

# 打印数据的维度
print(data.shape)