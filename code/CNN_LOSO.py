"""
跨被试情绪识别 - CNN + LOSO（简化版）
无验证集，只用测试集评估，训练固定epoch
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os
import time

# 设置路径
data_path = r"D:\obsidian笔记\zyz的obsidian仓库\大二下\脑机接口理论与实训\作业\EEG_emotion_recognition\data\dataset"
figure_path = r"D:\obsidian笔记\zyz的obsidian仓库\大二下\脑机接口理论与实训\作业\EEG_emotion_recognition\report\figures"

os.makedirs(figure_path, exist_ok=True)
os.makedirs(os.path.join(figure_path, "cross_subject_cnn_simple"), exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

EMOTIONS = ['厌恶', '恐惧', '悲伤', '中性', '开心']


class EmotionCNN(nn.Module):
    def __init__(self, num_classes=5):
        super(EmotionCNN, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1))
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1))
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )
    
    def forward(self, x):
        x = x.view(-1, 1, 62, 5)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


def load_all_subjects_data(data_path):
    """加载所有被试的数据（合并训练集和测试集）"""
    all_data = []
    all_labels = []
    
    for sub in range(1, 17):
        file_path = f"{data_path}\\{sub}.npz"
        data = np.load(file_path)
        
        train_data = data['train_data']
        train_label = data['train_label'].flatten()
        test_data = data['test_data']
        test_label = data['test_label'].flatten()
        
        subject_data = np.vstack([train_data, test_data])
        subject_labels = np.concatenate([train_label, test_label])
        
        all_data.append(subject_data)
        all_labels.append(subject_labels)
    
    return all_data, all_labels


def train_cnn_simple(train_data, train_labels, test_data, test_labels, epochs=50, lr=0.001):
    """简单训练：无验证集，固定epoch"""
    
    # 标准化
    scaler = StandardScaler()
    train_data_scaled = scaler.fit_transform(train_data)
    test_data_scaled = scaler.transform(test_data)
    
    # 数据加载器
    train_dataset = TensorDataset(torch.FloatTensor(train_data_scaled),
                                  torch.LongTensor(train_labels))
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    
    # 模型
    model = EmotionCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)  # 权重衰减防过拟合
    
    # 训练
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            output = model(batch_x)
            loss = criterion(output, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        
        if (epoch + 1) % 20 == 0:
            print(f"      Epoch {epoch+1}/{epochs}, Loss: {epoch_loss/len(train_loader):.4f}")
    
    # 测试
    model.eval()
    with torch.no_grad():
        test_tensor = torch.FloatTensor(test_data_scaled).to(device)
        output = model(test_tensor)
        _, pred = torch.max(output, 1)
        test_acc = accuracy_score(test_labels, pred.cpu().numpy())
    
    return test_acc


# 主程序
print("=" * 60)
print("跨被试情绪识别 - CNN + LOSO（简化版）")
print("固定epoch训练，无验证集")
print("=" * 60)

# 加载所有数据
print("\n正在加载所有被试数据...")
all_data, all_labels = load_all_subjects_data(data_path)

# 参数
EPOCHS = 50  # 固定训练50个epoch

# 存储结果
test_accuracies = []

start_total = time.time()

for test_sub in range(16):
    print(f"\n{'='*50}")
    print(f"第 {test_sub+1}/16 折: 测试被试 = {test_sub+1:02d}")
    print(f"{'='*50}")
    
    # 训练被试：除测试被试外的15个
    train_subjects = [i for i in range(16) if i != test_sub]
    
    # 合并训练数据
    train_data_list = [all_data[s] for s in train_subjects]
    train_labels_list = [all_labels[s] for s in train_subjects]
    
    train_data = np.vstack(train_data_list)
    train_labels = np.concatenate(train_labels_list)
    test_data = all_data[test_sub]
    test_labels = all_labels[test_sub]
    
    print(f"  训练被试: {[s+1 for s in train_subjects]}")
    print(f"  训练样本数: {len(train_data)}")
    print(f"  测试样本数: {len(test_data)}")
    
    # 训练和评估
    start_time = time.time()
    test_acc = train_cnn_simple(train_data, train_labels, test_data, test_labels, epochs=EPOCHS)
    elapsed_time = time.time() - start_time
    
    test_accuracies.append(test_acc)
    
    print(f"\n  ✅ 测试被试 {test_sub+1:02d} 测试准确率: {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"  耗时: {elapsed_time:.2f}秒")
    
    # 保存进度
    checkpoint = {
        'last_fold': test_sub,
        'accuracies': test_accuracies
    }
    checkpoint_path = os.path.join(figure_path, "cross_subject_cnn_simple", "checkpoint.npy")
    np.save(checkpoint_path, checkpoint)

# 汇总结果
print("\n" + "=" * 60)
print("CNN + LOSO 跨被试实验结果汇总（简化版）")
print("=" * 60)

mean_acc = np.mean(test_accuracies)
std_acc = np.std(test_accuracies)

print("\n各被试测试准确率:")
print("-" * 40)
for i, acc in enumerate(test_accuracies):
    print(f"  测试被试 {i+1:02d}: {acc*100:.2f}%")

print("-" * 40)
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
plt.title('CNN + LOSO 跨被试识别结果（简化版）')
plt.legend()
plt.grid(True, alpha=0.3)
for i, acc in enumerate(test_accuracies):
    plt.text(i+1, acc + 0.01, f'{acc*100:.0f}%', ha='center', fontsize=8)

plt.subplot(1, 2, 2)
plt.hist(test_accuracies, bins=10, color='steelblue', alpha=0.7, edgecolor='black')
plt.axvline(x=mean_acc, color='red', linestyle='--', label=f'平均: {mean_acc*100:.1f}%')
plt.xlabel('准确率')
plt.ylabel('频次')
plt.title('准确率分布')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
save_path = os.path.join(figure_path, "cross_subject_cnn_simple", "loso_results.png")
plt.savefig(save_path, dpi=150, bbox_inches='tight')
plt.close()

print(f"\n✅ 结果图已保存: {save_path}")

total_time = time.time() - start_total
print(f"\n总耗时: {total_time/60:.2f} 分钟")

# 输出最终结果
print("\n" + "=" * 60)
print("【实验结果 - 用于实验报告】")
print("=" * 60)
print(f"\nCNN 跨被试情绪识别 (留一被试交叉验证):")
print(f"  平均准确率: {mean_acc*100:.2f}%")
print(f"  标准差: {std_acc*100:.2f}%")
print(f"  训练轮数: {EPOCHS}")
print(f"  16折准确率: {[f'{acc*100:.1f}%' for acc in test_accuracies]}")
print("=" * 60)

print("\n✅ 所有结果已保存")