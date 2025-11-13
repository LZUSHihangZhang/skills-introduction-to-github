import numpy as np
import torch
import matplotlib.pyplot as plt

device = torch.device('cuda')
dtype = torch.float64

W = torch.tensor([[[-0.0313, -0.2248, -1.3315,  0.7883, -1.3462],
         [-0.1685, -0.0048, -0.3401,  1.2714, -0.9341],
         [ 0.0471,  1.7024,  0.3143, -0.3081,  0.8011],
         [ 2.6438, -1.6825,  2.6706,  0.3569,  0.6795],
         [ 1.0702, -1.9348, -0.7987,  0.1775,  0.6256]],

        [[-0.0360,  0.7939, -0.4232,  0.4593, -0.6502],
         [-0.7265, -2.7433,  1.1481,  1.4230,  2.4869],
         [-1.0163, -1.2180,  1.1239, -0.1836, -0.1643],
         [ 1.2211,  0.3122, -0.7169, -0.4488, -1.3100],
         [-1.0920, -0.7305, -0.9520,  0.3100, -0.0797]],

        [[ 1.4696, -1.1214,  1.1777, -0.0422,  0.5512],
         [-0.8399, -0.9885,  0.1730, -1.0236, -1.3923],
         [-0.8169, -2.0258, -2.0998, -0.2633,  0.3467],
         [ 0.5535,  0.4118,  0.8431,  2.2510,  0.0858],
         [-0.1706, -0.4554,  1.2941,  1.1973, -0.2914]],

        [[-0.0116,  0.2697, -1.1340, -0.2372, -2.5468],
         [ 1.3020, -0.2559,  1.3303, -0.0574, -1.4983],
         [-0.1120, -2.2889, -1.1641, -0.6920, -1.7336],
         [-1.5479, -1.2313, -1.1405,  0.2389,  0.1643],
         [-0.4666, -1.8309,  0.4093,  0.1562,  1.6284]]],dtype=dtype,device=device)

b = torch.tensor([[ 1.0259e+00, -3.3307e-03,  1.5309e+00, -2.0373e+00,  9.1609e-01],
        [ 4.3083e-01,  1.1510e+00, -2.3537e-01,  4.9245e-01,  1.6019e-03],
        [ 3.6744e-01, -3.3395e-01, -6.0726e-01,  1.5169e+00,  1.7063e-01],
        [-3.2610e-01,  1.8517e-01, -2.6289e-01,  8.8215e-01,  2.1298e+00]],dtype=dtype,device=device)

U = torch.tensor([[[-1.0767,  1.2645,  0.1221,  0.9400, -0.0892],
         [ 1.2015, -0.6546, -1.0569, -0.7446, -0.4628],
         [ 0.3262, -0.7775, -0.3014,  1.1622, -0.2059],
         [ 0.8499, -1.3132, -1.0413, -0.9157, -0.8246],
         [-1.9715,  1.5159, -1.3928, -0.0520, -1.5872]],

        [[ 2.1864,  2.0182,  0.8498,  0.8801, -0.3139],
         [ 1.0417,  1.7780,  0.8204,  0.0514, -1.2769],
         [-0.2799, -0.9227, -2.4192,  2.3227, -2.3728],
         [-3.3540, -2.7785, -1.8380, -0.0187, -0.7627],
         [-2.3413, -0.2117, -2.5518, -2.8803,  1.4136]],

        [[-0.5547, -1.0604, -2.2900,  0.6941, -5.0368],
         [ 0.1118, -0.5868,  1.6303,  0.2382,  1.8855],
         [ 0.1035,  1.2318,  0.1011,  0.9880,  1.6140],
         [ 3.2727,  0.6351, -0.8390, -2.3952, -1.5958],
         [-4.2180, -0.7910, -1.0316, -0.0575, -1.3799]],

        [[ 0.0181, -0.5420,  0.9630, -1.4849,  0.3089],
         [-0.7345,  0.4854,  0.0929, -1.1698,  1.2969],
         [ 0.6795, -2.0538, -0.0597,  1.8111,  0.0691],
         [-1.8278, -0.1870, -0.7477, -2.8817, -2.8006],
         [-0.9970, -1.8167,  0.5994, -0.2674, -3.2093]]],dtype=dtype,device=device)

c = torch.tensor([[ 0.0721,  1.9413, -0.2702,  0.7862, -2.0940],
        [-0.5937,  1.3797,  0.2545, -2.7527, -2.6192],
        [-0.6492,  0.6810, -1.3689, -1.2865, -1.1461],
        [ 3.5173, -0.3253, -1.2295, -0.4540, -2.5698]],device=device,dtype=dtype)


k = torch.tensor([[3,2,1,0,0],[3,2,1,0,0],[3,2,1,0,0],[3,2,1,0,0]],dtype=dtype, device=device)
x1 = torch.tensor([[1,0,0,0,0],[0,1,0,0,0]],dtype=dtype, device=device)
x2 = torch.tensor([[1,0,0,0,0],[0,1,0,0,0],[0,0,1,0,0],[0,0,0,1,0],[0,0,0,0,1]],dtype=dtype, device=device)
x3 = torch.tensor([[1,0,0,0,0],[0,1,0,0,0],[0,0,1,0,0],[0,0,0,1,0]],dtype=dtype, device=device)
x4 = torch.tensor([[1,0,0,0,0],[0,1,0,0,0],[0,0,1,0,0],[0,0,0,1,0],[0,0,0,0,1]],dtype=dtype, device=device)
indices = torch.cartesian_prod(
    torch.arange(len(x1)),
    torch.arange(len(x2)),
    torch.arange(len(x3)),
    torch.arange(len(x4))
)

# 使用索引选择向量并组合
x0 = torch.stack([
    x1[indices[:, 0]],
    x2[indices[:, 1]],
    x3[indices[:, 2]],
    x4[indices[:, 3]]
], dim=1)


# 方案1：使用正确的einsum
z = torch.einsum('ijk,mik->mij', W, x0)  # [4,5,5] @ [200,4,5] -> [200,4,5]
b_expanded = b.unsqueeze(0).expand(200, 4, 5)  # [4,5] -> [200,4,5]
z = z + b_expanded

h = torch.relu(z)  # [200,4,5]

# 第二层同样修正
y = torch.einsum('ijk,mik->mij', U, h)  # [4,5,5] @ [200,4,5] -> [200,4,5]
c_expanded = c.unsqueeze(0).expand(200, 4, 5)  # [4,5] -> [200,4,5]
y = y + c_expanded
# 1. 扩展 y 的维度以匹配 x0
print(y.shape)
print(x0.shape)
# 2. 哈达马积 (逐元素相乘)


k = k.unsqueeze(0).expand(200, 4, 5)
hadamard_product = x0 * k# [200, 4, 5]

# 3. 对dim1,2求和，得到向量
sum_vector = torch.sum(hadamard_product, dim=(1, 2))  # [200]

# 4. 对求和结果进行排序，得到排序索引
sorted_values, sorted_indices = torch.sort(sum_vector, descending=True)  # 从大到小排序

# 5. 根据排序索引重新排列 x0
x0_sorted = x0[sorted_indices]  # [200, 4, 5]


# 找到在 x0_sorted 中满足条件的样本
condition_mask1 = x0_sorted[:, 3,0] == 1
condition_scores1 = sorted_values[condition_mask1]  # 这些样本的得分

condition_mask2 = x0_sorted[:,3,1] == 1
condition_scores2 = sorted_values[condition_mask2]

condition_mask3 = x0_sorted[:,3,2] == 1
condition_scores3 = sorted_values[condition_mask3]

condition_mask4 = x0_sorted[:,3,3] == 1
condition_scores4= sorted_values[condition_mask4]

condition_mask5 = x0_sorted[:,3,4] == 1
condition_scores5= sorted_values[condition_mask4]


# 将直方图转换为折线图并合并到一个图中
plt.figure(figsize=(12, 8))

# 定义整数得分区间
all_scores = torch.cat([condition_scores1, condition_scores2, condition_scores3, condition_scores5])
score_min = int(all_scores.min().item())
score_max = int(all_scores.max().item())

# 创建整数分箱
bins = np.arange(score_min, score_max + 2)  # +2 确保包含最大值

# 计算每个学科的频数分布
hist1, bin_edges = np.histogram(condition_scores1.cpu().numpy(), bins=bins)
hist2, _ = np.histogram(condition_scores2.cpu().numpy(), bins=bins)
hist3, _ = np.histogram(condition_scores3.cpu().numpy(), bins=bins)
hist4, _ = np.histogram(condition_scores4.cpu().numpy(), bins=bins)
hist5, _ = np.histogram(condition_scores4.cpu().numpy(), bins=bins)
# 使用整数作为x坐标（每个区间的起始值）
bin_centers = bin_edges[:-1]

# 绘制折线图
plt.plot(bin_centers, hist1, 'o-', color='blue', linewidth=2, markersize=4, label='<1 hours')
plt.plot(bin_centers, hist2, 's-', color='purple', linewidth=2, markersize=4, label='1-3 hours')
plt.plot(bin_centers, hist3, '^-', color='green', linewidth=2, markersize=4, label='3-5 hours')
plt.plot(bin_centers, hist4, 'ro', linewidth=2, markersize=8, label='5-8 hours')
plt.plot(bin_centers, hist5, 'd-', color='black', linewidth=2, markersize=4, label='>8 hours')
plt.xlabel('Score')
plt.ylabel('Number of Samples')
plt.title('Score Distribution by Academic Discipline')
plt.legend()
plt.grid(True, alpha=0.3)
plt.xticks(bin_centers)  # 确保x轴只显示整数
plt.show()
