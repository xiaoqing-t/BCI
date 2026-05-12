"""
跨被试情绪识别 - MLP + LOSO (留一被试交叉验证)
使用表现最好的MLP模型
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import os
import time

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 设置路径
data_path = r"D:\obsidian笔记\zyz的obsidian仓库\大二下\脑机接口理论与实训\作业\EEG_emotion_recognition\data\dataset"
figure_path = r"D:\obsidian笔记\zyz的obsidian仓库\大二下\脑机接口理论与实训\作业\EEG_emotion_recognition\report\figures"

os.makedirs(figure_path, exist_ok=True)
os.makedirs(os.path.join(figure_path, "cross_subject"), exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

# MLP模型（表现最好的模型）
class MLP(nn.Module):
    def __init__(self, input_dim=310, hidden_dims=[256, 128, 64], output_dim=5, dropout=0.3):
        super(MLP, self).__init__()
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)

def load_all_subjects_data(data_path):
    """加载所有被试的数据（合并训练集和测试集）"""
    all_data = []
    all_labels = []
    
    for sub in range(1, 17):
        file_path = f"{data_path}\\{sub}.npz"
        data = np.load(file_path)
        
        # 合并该被试的训练集和测试集
        train_data = data['train_data']
        train_label = data['train_label'].flatten()
        test_data = data['test_data']
        test_label = data['test_label'].flatten()
        
        subject_data = np.vstack([train_data, test_data])
        subject_labels = np.concatenate([train_label, test_label])
        
        all_data.append(subject_data)
        all_labels.append(subject_labels)
        
        print(f"  被试 {sub:02d}: {len(subject_data)} 个样本")
    
    return all_data, all_labels

def train_and_evaluate(train_data, train_labels, test_data, test_labels, epochs=80):
    """训练MLP并评估"""
    # 标准化
    scaler = StandardScaler()
    train_data_scaled = scaler.fit_transform(train_data)
    test_data_scaled = scaler.transform(test_data)
    
    # 从训练集中划分验证集（20%）
    val_size = int(0.2 * len(train_data_scaled))
    indices = np.random.permutation(len(train_data_scaled))
    
    train_idx = indices[val_size:]
    val_idx = indices[:val_size]
    
    # 创建数据加载器
    train_dataset = TensorDataset(torch.FloatTensor(train_data_scaled[train_idx]),
                                  torch.LongTensor(train_labels[train_idx]))
    val_dataset = TensorDataset(torch.FloatTensor(train_data_scaled[val_idx]),
                                torch.LongTensor(train_labels[val_idx]))
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64)
    
    # 创建模型
    model = MLP().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    
    best_val_acc = 0
    best_model_state = None
    patience_counter = 0
    
    for epoch in range(epochs):
        # 训练
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            output = model(batch_x)
            loss = criterion(output, batch_y)
            loss.backward()
            optimizer.step()
        
        # 验证
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                output = model(batch_x)
                _, pred = torch.max(output, 1)
                correct += (pred == batch_y).sum().item()
                total += batch_y.size(0)
        val_acc = correct / total
        scheduler.step(val_acc)
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
        
        if patience_counter >= 15:
            break
    
    # 加载最佳模型并测试
    model.load_state_dict(best_model_state)
    model.eval()
    
    with torch.no_grad():
        test_tensor = torch.FloatTensor(test_data_scaled).to(device)
        output = model(test_tensor)
        _, pred = torch.max(output, 1)
        test_acc = accuracy_score(test_labels, pred.cpu().numpy())
    
    return test_acc

# 主程序
print("=" * 60)
print("跨被试情绪识别 - MLP + LOSO (留一被试交叉验证)")
print("=" * 60)

# 加载所有数据
print("\n正在加载所有被试数据...")
all_data, all_labels = load_all_subjects_data(data_path)

# LOSO交叉验证
test_accuracies = []

for test_sub in range(16):
    print(f"\n{'='*40}")
    print(f"第 {test_sub+1}/16 折: 测试被试 = 被试 {test_sub+1:02d}")
    print(f"{'='*40}")
    
    # 合并训练数据（除测试被试外的所有被试）
    train_data_list = []
    train_labels_list = []
    
    for sub in range(16):
        if sub != test_sub:
            train_data_list.append(all_data[sub])
            train_labels_list.append(all_labels[sub])
    
    train_data = np.vstack(train_data_list)
    train_labels = np.concatenate(train_labels_list)
    test_data = all_data[test_sub]
    test_labels = all_labels[test_sub]
    
    print(f"  训练被试: {[i+1 for i in range(16) if i != test_sub]}")
    print(f"  训练样本数: {len(train_data)}")
    print(f"  测试样本数: {len(test_data)}")
    
    # 训练和评估
    start_time = time.time()
    test_acc = train_and_evaluate(train_data, train_labels, test_data, test_labels)
    elapsed_time = time.time() - start_time
    
    test_accuracies.append(test_acc)
    print(f"  ✅ 测试准确率: {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"  耗时: {elapsed_time:.2f}秒")

# 汇总结果
print("\n" + "=" * 60)
print("MLP + LOSO 跨被试实验结果汇总")
print("=" * 60)

print("\n各被试作为测试集的结果:")
print("-" * 40)
for i, acc in enumerate(test_accuracies):
    print(f"  测试被试 {i+1:02d}: {acc*100:.2f}%")

print("-" * 40)
mean_acc = np.mean(test_accuracies)
std_acc = np.std(test_accuracies)
print(f"\n平均准确率: {mean_acc:.4f} ({mean_acc*100:.2f}%)")
print(f"标准差: {std_acc:.4f} ({std_acc*100:.2f}%)")
print(f"最高准确率: {np.max(test_accuracies):.4f} ({np.max(test_accuracies)*100:.2f}%)")
print(f"最低准确率: {np.min(test_accuracies):.4f} ({np.min(test_accuracies)*100:.2f}%)")

# 绘制结果图
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.bar(range(1, 17), test_accuracies, color='coral', alpha=0.7)
plt.axhline(y=mean_acc, color='red', linestyle='--', label=f'平均: {mean_acc*100:.1f}%')
plt.xlabel('测试被试编号')
plt.ylabel('准确率')
plt.title('MLP + LOSO 跨被试识别结果')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.hist(test_accuracies, bins=10, color='steelblue', alpha=0.7, edgecolor='black')
plt.axvline(x=mean_acc, color='red', linestyle='--', label=f'平均: {mean_acc*100:.1f}%')
plt.xlabel('准确率')
plt.ylabel('频次')
plt.title('LOSO准确率分布')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
save_path = os.path.join(figure_path, "cross_subject", "loso_results_mlp.png")
plt.savefig(save_path, dpi=150, bbox_inches='tight')
plt.close()

print(f"\n✅ 结果图已保存: {save_path}")
print("=" * 60)

# 输出最终结果
print("\n" + "=" * 60)
print("【跨被试实验结果 - 用于实验报告】")
print("=" * 60)
print(f"\nMLP + LOSO 跨被试情绪识别:")
print(f"  平均准确率: {mean_acc*100:.2f}%")
print(f"  标准差: {std_acc*100:.2f}%")
print(f"  16折准确率: {[f'{acc*100:.1f}%' for acc in test_accuracies]}")
print("=" * 60)