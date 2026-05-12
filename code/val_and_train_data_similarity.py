"""
验证训练集和验证集的时间相关性
"""
import numpy as np
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import StandardScaler

data_path = r"D:\obsidian笔记\zyz的obsidian仓库\大二下\脑机接口理论与实训\作业\EEG_emotion_recognition\data\dataset"

sub = 1
file_path = f"{data_path}\\{sub}.npz"
data = np.load(file_path)

train_data = data['train_data']
train_label = data['train_label'].flatten()

# 模拟你的划分方式
val_size = int(0.2 * len(train_data))
indices = np.random.permutation(len(train_data))
val_indices = indices[:val_size]
train_indices = indices[val_size:]

# 检查时间序号的分布
print("=" * 50)
print("时间相关性分析")
print("=" * 50)

# 看看随机抽取的验证集在原始序列中的位置分布
original_positions = np.arange(len(train_data))
val_positions = original_positions[val_indices]
train_positions = original_positions[train_indices]

print(f"验证集位置范围: [{val_positions.min()}, {val_positions.max()}]")
print(f"训练集位置范围: [{train_positions.min()}, {train_positions.max()}]")

# 检查最近邻距离
from sklearn.neighbors import NearestNeighbors

# 计算每个验证样本到最近训练样本的距离
nbrs = NearestNeighbors(n_neighbors=1, metric='euclidean')
nbrs.fit(train_data[train_indices])

distances, _ = nbrs.kneighbors(train_data[val_indices])
print(f"\n验证集到最近训练集的平均距离: {distances.mean():.4f}")
print(f"验证集到最近训练集的最小距离: {distances.min():.4f}")

# 对比：真正的测试集到训练集的距离
test_file_path = f"{data_path}\\{sub}.npz"
test_data_raw = np.load(test_file_path)['test_data']
scaler = StandardScaler()
train_data_scaled = scaler.fit_transform(train_data)
test_data_scaled = scaler.transform(test_data_raw)

nbrs.fit(train_data_scaled[train_indices])
test_distances, _ = nbrs.kneighbors(test_data_scaled)
print(f"\n测试集到训练集的平均距离: {test_distances.mean():.4f}")

print("\n结论：")
if distances.mean() < test_distances.mean():
    print(" 验证集与训练集的距离 < 测试集与训练集的距离")
    print("→ 验证集太容易，不能代表真实测试性能")