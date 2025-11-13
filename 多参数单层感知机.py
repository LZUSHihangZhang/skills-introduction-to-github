import pandas as pd
import torch
import numpy as np
import matplotlib.pyplot as plt

device = torch.device('cuda')
dtype = torch.float64

class One_Perceptron:
    def __init__(self,Sample):
        self.Sample = Sample
        self.d_x = self.Sample.shape[1]
        self.d_h = self.Sample.shape[1]
        self.W = torch.randn(4,self.d_h, self.d_x, requires_grad=True,device=device,dtype=dtype)
        self.b = torch.randn(4,self.d_h, requires_grad=True,device=device,dtype=dtype)



    def nn(self):
        y0 = self.Sample[[4, 5, 6, 7], :, :]
        x0 = self.Sample[[0, 1, 2, 3], :, :]
        # 向量化计算
        # 使用 einsum: [4,5,5] @ [4,5,49] -> [4,5,49]
        y = torch.einsum('ijk,ikm->ijm', self.W, x0)  # [4, 5, 49]

        # 添加偏置: [4,5] -> [4,5,49]
        b_expanded = self.b.unsqueeze(2).expand(4, 5, 49)
        y = y + b_expanded


        return torch.sum((y0 - y) ** 2)

    def Learning(self):
        optimizer = torch.optim.Adam([self.W, self.b], lr=0.01)
        num_epochs = 2000
        L = np.zeros(num_epochs)

        for epoch in range(num_epochs):
            optimizer.zero_grad()
            Loss = self.nn()
            Loss.backward()
            optimizer.step()

            if epoch % 100 == 0:
                print(f"Epoch {epoch}, Loss: {Loss.item():.6f}")
            L[epoch] = Loss.detach().cpu().numpy()

        # 优化后的画图部分
        plt.figure(figsize=(10, 6))  # 设置图片尺寸
        plt.plot(range(num_epochs), L, 'r-', linewidth=1.5, label='Training Loss')
        plt.xlabel('Epoch Number', fontsize=12)
        plt.ylabel('Loss', fontsize=12)
        plt.title('Training Loss Curve', fontsize=14)
        plt.grid(True, alpha=0.3)  # 添加网格线
        plt.legend()
        plt.tight_layout()  # 自动调整布局
        plt.show()


    def Wb(self):
        return self.W,self.b


def create_gender_matrix_from_text(df, gender_column='您的性别（必填）'):

    n_samples = len(df)
    # 创建 5 x n_samples 的零矩阵
    matrix = np.zeros((5, n_samples))

    # 遍历每个样本
    for i, gender in enumerate(df[gender_column]):
        if gender == '男':
            matrix[0, i] = 1  # 男性 -> [1,0,0,0]^T
        elif gender == '女':
            matrix[1, i] = 1  # 女性 -> [0,1,0,0]^T
        # 其他情况保持为 [0,0,0,0]^T

    return matrix


def create_years_matrix_from_text(df, years_column='您的年级（必填）'):

    n_samples = len(df)
    # 创建 5 x n_samples 的零矩阵
    matrix = np.zeros((5, n_samples))

    # 遍历每个样本
    for i, years in enumerate(df[years_column]):
        if years == '大一':
            matrix[0, i] = 1
        elif years == '大二':
            matrix[1, i] = 1
        elif years == '大三':
            matrix[2, i] = 1
        elif years == '大四':
            matrix[3, i] = 1
        elif years == '研究生及以上':
            matrix[4, i] =1

    return matrix


def create_major_matrix_from_text(df, time_column='您的专业类别（必填）'):

    n_samples = len(df)
    # 创建 5 x n_samples 的零矩阵
    matrix = np.zeros((5, n_samples))

    # 遍历每个样本
    for i, major in enumerate(df[time_column]):
        if major == '文科':
            matrix[0, i] = 1
        elif major == '理科':
            matrix[1, i] = 1
        elif major == '工科':
            matrix[2, i] = 1
        elif major == '医科':
            matrix[3, i] = 1
    return matrix

def create_time_matrix_from_text(df, gender_column='您平均每天上网时长大约是（必填）'):

    n_samples = len(df)
    # 创建 5 x n_samples 的零矩阵
    matrix = np.zeros((5, n_samples))

    # 遍历每个样本
    for i, time in enumerate(df[gender_column]):
        if time == '1 小时以内':
            matrix[0, i] = 1
        elif time == '1-3 小时':
            matrix[1, i] = 1
        elif time == '3-5 小时':
            matrix[2, i] = 1
        elif time == '5-8 小时':
            matrix[3, i] = 1
        elif time == '8 小时以上':
            matrix[4 ,i] = 1
    return matrix

def question1(df, question_column='您是否在网络上发表过不当言论（如辱骂、造谣、传播他人隐私信息等）（必填）'):

    n_samples = len(df)
    # 创建 5 x n_samples 的零矩阵
    matrix = np.zeros((5, n_samples))

    # 遍历每个样本
    for i, j in enumerate(df[question_column]):
        if j == '经常':
            matrix[0, i] = 1
        elif j == '偶尔':
            matrix[1, i] = 1
        elif j == '从未':
            matrix[2, i] = 1
        elif j == '不清楚什么是不当言论':
            matrix[3, i] = 1
    return matrix


def question2(df, question_column='您是否在网络上看见过他人的不当言论（必填）'):

    n_samples = len(df)
    # 创建 5 x n_samples 的零矩阵
    matrix = np.zeros((5, n_samples))

    # 遍历每个样本
    for i, j in enumerate(df[question_column]):
        if j == '经常':
            matrix[0, i] = 1
        elif j == '偶尔':
            matrix[1, i] = 1
        elif j == '从未':
            matrix[2, i] = 1
        elif j == '不清楚什么是不当言论':
            matrix[3, i] = 1
    return matrix


def question3(df, question_column='您是否在网络上接触过他人针对您的不当言论（必填）'):

    n_samples = len(df)
    # 创建 5 x n_samples 的零矩阵
    matrix = np.zeros((5, n_samples))

    # 遍历每个样本
    for i, j in enumerate(df[question_column]):
        if j == '经常':
            matrix[0, i] = 1
        elif j == '偶尔':
            matrix[1, i] = 1
        elif j == '从未':
            matrix[2, i] = 1
        elif j == '不清楚什么是不当言论':
            matrix[3, i] = 1
    return matrix


def question4(df, question_column='您是否了解网络版权相关知识（如转载他人作品需注明来源等）（必填）'):

    n_samples = len(df)
    # 创建 5 x n_samples 的零矩阵
    matrix = np.zeros((5, n_samples))

    # 遍历每个样本
    for i, j in enumerate(df[question_column]):
        if j == '非常了解，严格遵守':
            matrix[0, i] = 1
        elif j == '了解一些，基本遵守':
            matrix[1, i] = 1
        elif j == '不太了解，偶尔会忽略':
            matrix[2, i] = 1
        elif j == '完全不了解':
            matrix[3, i] = 1
    return matrix




df = pd.read_excel('1.xlsx')
gender_matrix = torch.from_numpy(create_gender_matrix_from_text(df)).to(device).to(dtype)
years_matrix = torch.from_numpy(create_years_matrix_from_text(df) ).to(device).to(dtype)
major_matrix = torch.from_numpy(create_major_matrix_from_text(df)).to(device).to(dtype)
time_matrix = torch.from_numpy(create_time_matrix_from_text(df)).to(device).to(dtype)
question1_matrix = torch.from_numpy(question1(df)).to(device).to(dtype)
question2_matrix = torch.from_numpy(question2(df)).to(device).to(dtype)
question3_matrix = torch.from_numpy(question3(df)).to(device).to(dtype)
question4_matrix = torch.from_numpy(question4(df)).to(device).to(dtype)
tensor = torch.stack([gender_matrix,years_matrix,major_matrix,time_matrix,question1_matrix,question2_matrix,question3_matrix,question4_matrix], dim=0)

nn = One_Perceptron(tensor)
nn.Learning()
print(nn.Wb())


