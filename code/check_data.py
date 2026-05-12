"""
检查数据结构和内容
"""
import numpy as np

# 设置数据路径（根据你的目录结构）
data_path = r"D:\obsidian笔记\zyz的obsidian仓库\大二下\脑机接口理论与实训\作业\EEG_emotion_recognition\data\dataset"

# 加载第一个被试的数据（注意：文件是 1.npz, 2.npz, ...）
file_path = f"{data_path}\\1.npz"
data = np.load(file_path)

print("=" * 50)
print("数据文件包含的键：", data.keys())
print("=" * 50)

# 查看训练数据
train_data = data['train_data']
train_label = data['train_label'].flatten()
test_data = data['test_data']
test_label = data['test_label'].flatten()

print(f"训练数据形状: {train_data.shape}")
print(f"训练标签形状: {train_label.shape}")
print(f"测试数据形状: {test_data.shape}")
print(f"测试标签形状: {test_label.shape}")

# 查看数据范围
print(f"\n训练数据范围: [{train_data.min():.4f}, {train_data.max():.4f}]")
print(f"训练标签唯一值: {np.unique(train_label)}")

# 查看标签分布（标签已经是0-4）
unique, counts = np.unique(train_label, return_counts=True)
print("\n训练集标签分布:")
emotions = {0: "厌恶", 1: "恐惧", 2: "悲伤", 3: "中性", 4: "开心"}
for u, c in zip(unique, counts):
    print(f"  标签 {int(u)} ({emotions[int(u)]}): {c} 个样本")

# 测试集标签分布
unique_test, counts_test = np.unique(test_label, return_counts=True)
print("\n测试集标签分布:")
for u, c in zip(unique_test, counts_test):
    print(f"  标签 {int(u)} ({emotions[int(u)]}): {c} 个样本")

print("\n" + "=" * 50)
print("检查所有16个被试的数据规模:")
print("=" * 50)

for sub in range(1, 17):
    file_path = f"{data_path}\\{sub}.npz"
    data = np.load(file_path)
    train_data = data['train_data']
    test_data = data['test_data']
    print(f"Subject {sub:02d}: train={train_data.shape[0]}, test={test_data.shape[0]}")