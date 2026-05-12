"""
被试依赖情绪识别 - 1D CNN模型
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import time
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 设置路径
data_path = r"D:\obsidian笔记\zyz的obsidian仓库\大二下\脑机接口理论与实训\作业\EEG_emotion_recognition\data\dataset"
figure_path = r"D:\obsidian笔记\zyz的obsidian仓库\大二下\脑机接口理论与实训\作业\EEG_emotion_recognition\report\figures"

# 创建文件夹
os.makedirs(figure_path, exist_ok=True)
os.makedirs(os.path.join(figure_path, "cnn_1d"), exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

# 情绪标签
EMOTIONS = ['厌恶', '恐惧', '悲伤', '中性', '开心']

class EmotionCNN1D(nn.Module):
    """1D CNN模型，处理310维特征向量"""
    def __init__(self, input_dim=310, num_classes=5):
        super(EmotionCNN1D, self).__init__()
        
        # 输入: (batch, 1, 310)
        self.conv1 = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2)
        )  # -> (64, 155)
        
        self.conv2 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2)
        )  # -> (128, 77)
        
        self.conv3 = nn.Sequential(
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2)
        )  # -> (256, 38)
        
        self.conv4 = nn.Sequential(
            nn.Conv1d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )  # -> (512, 1)
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        # x shape: (batch, 310) -> (batch, 1, 310)
        x = x.view(-1, 1, 310)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = x.view(x.size(0), -1)  # 展平
        x = self.classifier(x)
        return x

def load_subject_data(data_path, subject_id):
    """加载单个被试的数据"""
    file_path = f"{data_path}\\{subject_id}.npz"
    data = np.load(file_path)
    
    train_data = data['train_data']
    train_label = data['train_label'].flatten()
    test_data = data['test_data']
    test_label = data['test_label'].flatten()
    
    return train_data, train_label, test_data, test_label

def train_cnn1d(model, train_loader, val_loader, epochs=100, lr=0.001, patience=20):
    """训练1D CNN模型"""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    
    best_val_acc = 0
    best_model_state = None
    patience_counter = 0
    history = {'train_loss': [], 'val_acc': []}
    
    for epoch in range(epochs):
        # 训练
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
        
        avg_loss = epoch_loss / len(train_loader)
        history['train_loss'].append(avg_loss)
        
        # 验证
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                output = model(batch_x)
                _, pred = torch.max(output, 1)
                correct += (pred == batch_y).sum().item()
                total += batch_y.size(0)
        val_acc = correct / total
        history['val_acc'].append(val_acc)
        
        scheduler.step(val_acc)
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
        
        # 早停
        if patience_counter >= patience:
            print(f"    早停于 epoch {epoch+1}")
            break
        
        # 打印进度
        if (epoch + 1) % 20 == 0:
            print(f"    Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, Val Acc: {val_acc:.4f}")
    
    # 加载最佳模型
    model.load_state_dict(best_model_state)
    return model, history, best_val_acc

def plot_training_curves(history, subject_id, save_path):
    """绘制训练曲线"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # 损失曲线
    axes[0].plot(history['train_loss'], color='blue')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title(f'被试 {subject_id} - 训练损失')
    axes[0].grid(True)
    
    # 准确率曲线
    axes[1].plot(history['val_acc'], color='green')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title(f'被试 {subject_id} - 验证准确率')
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    已保存训练曲线: {save_path}")

def plot_confusion_matrix(y_true, y_pred, subject_id, save_path):
    """绘制混淆矩阵"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=EMOTIONS, yticklabels=EMOTIONS)
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.title(f'被试 {subject_id} - 1D CNN 混淆矩阵')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    已保存混淆矩阵: {save_path}")

# 主程序
print("=" * 60)
print("被试依赖情绪识别 - 1D CNN模型")
print("=" * 60)

all_results = []

for sub in range(1, 17):
    print(f"\n{'='*40}")
    print(f"正在处理被试 {sub:02d}")
    print(f"{'='*40}")
    
    # 加载数据
    train_data, train_label, test_data, test_label = load_subject_data(data_path, sub)
    
    # 标准化
    scaler = StandardScaler()
    train_data = scaler.fit_transform(train_data)
    test_data = scaler.transform(test_data)
    
    # 按时间顺序划分验证集（最后15%作为验证集）
    val_size = int(0.15 * len(train_data))
    
    train_data_time = train_data[:-val_size]
    train_label_time = train_label[:-val_size]
    val_data_time = train_data[-val_size:]
    val_label_time = train_label[-val_size:]
    
    print(f"  训练集大小: {len(train_data_time)} ({len(train_data_time)/len(train_data)*100:.1f}%)")
    print(f"  验证集大小: {len(val_data_time)} ({len(val_data_time)/len(train_data)*100:.1f}%)")
    print(f"  测试集大小: {len(test_data)}")
    
    # 创建数据加载器
    train_dataset = TensorDataset(torch.FloatTensor(train_data_time), 
                                  torch.LongTensor(train_label_time))
    val_dataset = TensorDataset(torch.FloatTensor(val_data_time), 
                                torch.LongTensor(val_label_time))
    test_dataset = TensorDataset(torch.FloatTensor(test_data), 
                                 torch.LongTensor(test_label))
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64)
    test_loader = DataLoader(test_dataset, batch_size=64)
    
    # 创建模型
    model = EmotionCNN1D().to(device)
    
    # 训练
    start_time = time.time()
    model, history, best_val_acc = train_cnn1d(model, train_loader, val_loader)
    elapsed_time = time.time() - start_time
    
    # 最终测试评估
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            output = model(batch_x)
            _, pred = torch.max(output, 1)
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(batch_y.numpy())
    
    test_acc = accuracy_score(all_labels, all_preds)
    
    # 保存结果
    result = {
        'subject': sub,
        'best_val_acc': best_val_acc,
        'test_acc': test_acc,
        'time': elapsed_time
    }
    all_results.append(result)
    
    print(f"\n  ✅ 被试 {sub:02d} 结果:")
    print(f"     最佳验证准确率: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
    print(f"     测试准确率: {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"     耗时: {elapsed_time:.2f}秒")
    
    # 保存图片
    curve_path = os.path.join(figure_path, "cnn_1d", f"sub{sub:02d}_curves.png")
    cm_path = os.path.join(figure_path, "cnn_1d", f"sub{sub:02d}_confusion_matrix.png")
    
    plot_training_curves(history, sub, curve_path)
    plot_confusion_matrix(all_labels, all_preds, sub, cm_path)
    
    # 打印分类报告
    print(f"\n  分类报告:")
    print(classification_report(all_labels, all_preds, target_names=EMOTIONS, digits=4))

# 汇总所有被试结果
print("\n" + "=" * 60)
print("1D CNN 实验结果汇总")
print("=" * 60)

print("\n各被试详细结果:")
print("-" * 55)
print(f"{'被试':<10} {'验证准确率':<15} {'测试准确率':<15} {'耗时(秒)':<10}")
print("-" * 55)
for r in all_results:
    print(f"被试 {r['subject']:02d}      {r['best_val_acc']*100:>6.2f}%        {r['test_acc']*100:>6.2f}%        {r['time']:>6.2f}")

print("-" * 55)

val_accs = [r['best_val_acc'] for r in all_results]
test_accs = [r['test_acc'] for r in all_results]

print(f"\n验证集 - 平均准确率: {np.mean(val_accs):.4f} ({np.mean(val_accs)*100:.2f}%) ± {np.std(val_accs):.4f}")
print(f"测试集 - 平均准确率: {np.mean(test_accs):.4f} ({np.mean(test_accs)*100:.2f}%) ± {np.std(test_accs):.4f}")
print(f"最高测试准确率: {np.max(test_accs):.4f} ({np.max(test_accs)*100:.2f}%)")
print(f"最低测试准确率: {np.min(test_accs):.4f} ({np.min(test_accs)*100:.2f}%)")

# 绘制汇总柱状图
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 测试准确率柱状图
axes[0].bar(range(1, 17), test_accs, color='steelblue', alpha=0.7)
axes[0].axhline(y=np.mean(test_accs), color='red', linestyle='--', 
                label=f'平均值: {np.mean(test_accs)*100:.1f}%')
axes[0].set_xlabel('被试编号')
axes[0].set_ylabel('准确率')
axes[0].set_title('1D CNN - 各被试测试准确率')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# 验证准确率柱状图
axes[1].bar(range(1, 17), val_accs, color='green', alpha=0.7)
axes[1].axhline(y=np.mean(val_accs), color='red', linestyle='--', 
                label=f'平均值: {np.mean(val_accs)*100:.1f}%')
axes[1].set_xlabel('被试编号')
axes[1].set_ylabel('准确率')
axes[1].set_title('1D CNN - 各被试验证准确率')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
summary_path = os.path.join(figure_path, "cnn_1d", "all_subjects_summary.png")
plt.savefig(summary_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"\n已保存汇总图: {summary_path}")

# 绘制准确率分布直方图
plt.figure(figsize=(10, 5))
plt.hist(test_accs, bins=10, color='steelblue', alpha=0.7, edgecolor='black')
plt.axvline(x=np.mean(test_accs), color='red', linestyle='--', 
            label=f'平均值: {np.mean(test_accs)*100:.1f}%')
plt.xlabel('准确率')
plt.ylabel('被试数量')
plt.title('1D CNN 测试准确率分布')
plt.legend()
plt.grid(True, alpha=0.3)

hist_path = os.path.join(figure_path, "cnn_1d", "accuracy_distribution.png")
plt.savefig(hist_path, dpi=150, bbox_inches='tight')
plt.close()

print("\n" + "=" * 60)
print(f"✅ 所有结果和图片已保存到: {figure_path}/cnn_1d/")
print("=" * 60)

# 输出最终结果汇总
print("\n" + "=" * 60)
print("【1D CNN 实验结果汇总 - 用于实验报告】")
print("=" * 60)
print(f"\n1D CNN 被试依赖情绪识别:")
print(f"  平均准确率: {np.mean(test_accs)*100:.2f}%")
print(f"  标准差: {np.std(test_accs)*100:.2f}%")
print(f"  16个被试准确率: {[f'{acc*100:.1f}%' for acc in test_accs]}")
print("=" * 60)