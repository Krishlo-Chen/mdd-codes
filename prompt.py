import os
import random
import numpy as np

# 指定txt文件和npy文件所在目录
txt_directory = '/home/jia/momask-codes/dataset/HumanML3D/texts/'
npy_directory = '/home/jia/momask-codes/dataset/HumanML3D/new_joint_vecs/'
output_directory = '/home/jia/momask-codes/assets/'

# 获取txt目录中的所有txt文件
txt_files = [f for f in os.listdir(txt_directory) if f.endswith('.txt')]

# 随机选取100个txt文件
selected_files = random.sample(txt_files, min(500, len(txt_files)))

# 存放处理后的文本
processed_lines = []

for file in selected_files:
    txt_file_path = os.path.join(txt_directory, file)
    npy_file_name = file.replace('.txt', '.npy')
    npy_file_path = os.path.join(npy_directory, npy_file_name)

    # 检查npy文件是否存在
    if os.path.exists(npy_file_path):
        # 读取npy文件的shape并获取第一维
        npy_shape = np.load(npy_file_path).shape
        first_dim = npy_shape[0]

        with open(txt_file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            if lines:
                # 随机选取一行文本
                selected_line = random.choice(lines)
                # 删除#开始的内容
                processed_line = selected_line.split('#')[0].strip()
                # 如果结果没有句号，添加句号
                if not processed_line.endswith('.'):
                    processed_line += '.'
                # 添加npy的第一维到文本末尾
                processed_line += f'#{first_dim}'
                processed_lines.append(processed_line)

# 将处理后的文本保存到指定目录的prompt.txt中
output_file = os.path.join(output_directory, 'prompt500.txt')

with open(output_file, 'w', encoding='utf-8') as f:
    for line in processed_lines:
        f.write(line + '\n')

print(f"处理完成，文件已保存到 {output_file}")
