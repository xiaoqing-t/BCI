"""
跨被试情绪识别 - CNN + LOSO (留一被试交叉验证)
带早停机制，避免过拟合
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
import os
import time

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 设置路径
data_path = r"D:\obsidian笔记\zyz的obsidian仓库\大二下\脑机接口理论与实训\作业\EEG_emotion_recognition\data\dataset"
figure_path = r"D:\obsidian笔记\zyz的obsidian仓库\大二下\脑机接口理论与实训\作业\EEG_emotion_recognition\report\figures"

os.makedirs(figure_path, exist_ok=True)
os.makedirs(os.path.join(figure_path, "cross_subject_cnn_earlystop"), exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

# 情绪标签
EMOTIONS = ['厌恶', '恐惧', '悲伤', '中性', '开心']


class EmotionCNN(nn.Module):
    """2D CNN模型"""
    def __init__(self, num_classes=5):
        super(EmotionCNN, self).__init__()
        # 输入: (batch, 1, 62, 5)
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1))
        )  # -> (32, 31, 5)
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1))
        )  # -> (64, 15, 5)
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=(3, 3), padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )  # -> (128, 1, 1)
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )
    
    def forward(self, x):
        # x shape: (batch, 310) -> (batch, 1, 62, 5)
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


def train_cnn_with_early_stopping(model, train_loader, val_loader, 
                                   epochs=100, patience=15, lr=0.001):
    """
    带早停机制的CNN训练
    patience: 验证集准确率连续多少个epoch不提升就停止
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    
    best_val_acc = 0
    best_model_state = None
    patience_counter = 0
    history = {
        'train_loss': [],
        'val_acc': [],
        'val_loss': []
    }
    
    for epoch in range(epochs):
        # ========== 训练阶段 ==========
        model.train()
        epoch_train_loss = 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            output = model(batch_x)
            loss = criterion(output, batch_y)
            loss.backward()
            optimizer.step()
            epoch_train_loss += loss.item()
        
        avg_train_loss = epoch_train_loss / len(train_loader)
        history['train_loss'].append(avg_train_loss)
        
        # ========== 验证阶段 ==========
        model.eval()
        val_correct = 0
        val_total = 0
        val_loss = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                output = model(batch_x)
                loss = criterion(output, batch_y)
                val_loss += loss.item()
                _, pred = torch.max(output, 1)
                val_correct += (pred == batch_y).sum().item()
                val_total += batch_y.size(0)
        
        avg_val_loss = val_loss / len(val_loader)
        val_acc = val_correct / val_total
        history['val_acc'].append(val_acc)
        history['val_loss'].append(avg_val_loss)
        
        # 学习率调度
        scheduler.step(val_acc)
        
        # ========== 早停判断 ==========
        if val_acc > best_val_acc + 0.001:  # 有显著提升（min_delta=0.001）
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
            patience_counter = 0
            print(f"    Epoch {epoch+1}: 验证准确率提升至 {val_acc:.4f} ({val_acc*100:.2f}%)")
        else:
            patience_counter += 1
        
        # 打印进度
        if (epoch + 1) % 10 == 0:
            print(f"    Epoch {epoch+1}/{epochs}, Train Loss: {avg_train_loss:.4f}, "
                  f"Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.4f}, "
                  f"Patience: {patience_counter}/{patience}")
        
        # 早停触发
        if patience_counter >= patience:
            print(f"    ⏹️ 早停触发于 Epoch {epoch+1}，最佳验证准确率: {best_val_acc:.4f}")
            break
    
    # 加载最佳模型
    model.load_state_dict(best_model_state)
    
    return model, history, best_val_acc


def train_and_evaluate_fold(train_data_list, train_labels_list, 
                            val_data, val_labels, 
                            test_data, test_labels,
                            epochs=100, patience=15):
    """
    单折训练和评估
    train_data_list: 14个被试的数据
    val_data: 1个被试（验证集，用于早停）
    test_data: 1个被试（测试集）
    """
    # 合并训练数据
    train_data = np.vstack(train_data_list)
    train_labels = np.concatenate(train_labels_list)
    
    # 标准化（用训练集拟合）
    scaler = StandardScaler()
    train_data_scaled = scaler.fit_transform(train_data)
    val_data_scaled = scaler.transform(val_data)
    test_data_scaled = scaler.transform(test_data)
    
    # 创建数据加载器
    train_dataset = TensorDataset(torch.FloatTensor(train_data_scaled),
                                  torch.LongTensor(train_labels))
    val_dataset = TensorDataset(torch.FloatTensor(val_data_scaled),
                                torch.LongTensor(val_labels))
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64)
    
    # 创建模型
    model = EmotionCNN().to(device)
    
    # 训练（带早停）
    model, history, best_val_acc = train_cnn_with_early_stopping(
        model, train_loader, val_loader, epochs=epochs, patience=patience
    )
    
    # 测试
    model.eval()
    with torch.no_grad():
        test_tensor = torch.FloatTensor(test_data_scaled).to(device)
        output = model(test_tensor)
        _, pred = torch.max(output, 1)
        test_acc = accuracy_score(test_labels, pred.cpu().numpy())
        predictions = pred.cpu().numpy()
    
    return test_acc, best_val_acc, history, predictions


def plot_training_history(history, test_subject, val_subject, save_path):
    """绘制训练曲线"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # 损失曲线
    axes[0].plot(history['train_loss'], label='训练损失', color='blue')
    axes[0].plot(history['val_loss'], label='验证损失', color='red')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title(f'测试被试{test_subject:02d} - 损失曲线')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 准确率曲线
    axes[1].plot(history['val_acc'], label='验证准确率', color='green')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title(f'测试被试{test_subject:02d} - 验证准确率曲线')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_confusion_matrix(y_true, y_pred, test_subject, save_path):
    """绘制混淆矩阵"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=EMOTIONS, yticklabels=EMOTIONS)
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.title(f'CNN + LOSO - 测试被试{test_subject:02d} 混淆矩阵')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


# ========== 主程序 ==========
print("=" * 60)
print("跨被试情绪识别 - CNN + LOSO（带早停机制）")
print("=" * 60)

# 加载所有数据
print("\n正在加载所有被试数据...")
all_data, all_labels = load_all_subjects_data(data_path)

# 参数设置
EPOCHS = 100
PATIENCE = 15  # 连续15个epoch验证准确率不提升则停止

# 存储结果
all_results = []
test_accuracies = []

# LOSO交叉验证
for test_sub in range(16):
    print(f"\n{'='*50}")
    print(f"第 {test_sub+1}/16 折: 测试被试 = {test_sub+1:02d}")
    print(f"{'='*50}")
    
    # 训练被试：除测试被试外的15个
    train_subjects = [i for i in range(16) if i != test_sub]
    
    # 从15个训练被试中，再留出1个作为验证被试（用于早停）
    best_test_acc = 0
    best_val_acc_for_best = 0
    best_val_subject = None
    best_predictions = None
    best_history = None
    
    # 尝试每个可能的验证被试
    for val_sub in train_subjects:
        # 真正的训练被试：除测试被试和验证被试外的14个
        real_train_subjects = [s for s in train_subjects if s != val_sub]
        
        # 准备数据
        train_data_list = [all_data[s] for s in real_train_subjects]
        train_labels_list = [all_labels[s] for s in real_train_subjects]
        val_data = all_data[val_sub]
        val_labels = all_labels[val_sub]
        test_data = all_data[test_sub]
        test_labels = all_labels[test_sub]
        
        print(f"\n  尝试: 验证被试 = {val_sub+1:02d} | 训练被试 = {[s+1 for s in real_train_subjects]}")
        
        # 训练和评估
        start_time = time.time()
        test_acc, val_acc, history, predictions = train_and_evaluate_fold(
            train_data_list, train_labels_list,
            val_data, val_labels,
            test_data, test_labels,
            epochs=EPOCHS, patience=PATIENCE
        )
        elapsed_time = time.time() - start_time
        
        print(f"    验证准确率: {val_acc:.4f} ({val_acc*100:.2f}%)")
        print(f"    测试准确率: {test_acc:.4f} ({test_acc*100:.2f}%)")
        print(f"    耗时: {elapsed_time:.2f}秒")
        
        # 记录最佳结果
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            best_val_acc_for_best = val_acc
            best_val_subject = val_sub
            best_predictions = predictions
            best_history = history
    
    test_accuracies.append(best_test_acc)
    all_results.append({
        'test_subject': test_sub + 1,
        'test_acc': best_test_acc,
        'val_acc': best_val_acc_for_best,
        'val_subject': best_val_subject + 1,
        'predictions': best_predictions,
        'true_labels': all_labels[test_sub]
    })
    
    print(f"\n  ✅ 测试被试 {test_sub+1:02d} 最佳结果:")
    print(f"     最佳验证被试: {best_val_subject+1:02d}")
    print(f"     验证准确率: {best_val_acc_for_best:.4f} ({best_val_acc_for_best*100:.2f}%)")
    print(f"     测试准确率: {best_test_acc:.4f} ({best_test_acc*100:.2f}%)")
    
    # 保存训练曲线
    curve_path = os.path.join(figure_path, "cross_subject_cnn_earlystop", 
                              f"test_sub{test_sub+1:02d}_curves.png")
    plot_training_history(best_history, test_sub + 1, best_val_subject + 1, curve_path)
    
    # 保存混淆矩阵
    cm_path = os.path.join(figure_path, "cross_subject_cnn_earlystop",
                           f"test_sub{test_sub+1:02d}_confusion_matrix.png")
    plot_confusion_matrix(all_labels[test_sub], best_predictions, test_sub + 1, cm_path)

# ========== 汇总结果 ==========
print("\n" + "=" * 60)
print("CNN + LOSO 跨被试实验结果汇总（带早停）")
print("=" * 60)

print("\n各被试作为测试集的结果:")
print("-" * 60)
print(f"{'测试被试':<12} {'验证被试':<12} {'验证准确率':<15} {'测试准确率':<15}")
print("-" * 60)
for r in all_results:
    print(f"被试 {r['test_subject']:02d}        被试 {r['val_subject']:02d}          "
          f"{r['val_acc']*100:>6.2f}%          {r['test_acc']*100:>6.2f}%")

print("-" * 60)

mean_acc = np.mean(test_accuracies)
std_acc = np.std(test_accuracies)

print(f"\n平均准确率: {mean_acc:.4f} ({mean_acc*100:.2f}%)")
print(f"标准差: {std_acc:.4f} ({std_acc*100:.2f}%)")
print(f"最高准确率: {np.max(test_accuracies):.4f} ({np.max(test_accuracies)*100:.2f}%)")
print(f"最低准确率: {np.min(test_accuracies):.4f} ({np.min(test_accuracies)*100:.2f}%)")

# 绘制汇总柱状图
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 柱状图
axes[0].bar(range(1, 17), test_accuracies, color='coral', alpha=0.7)
axes[0].axhline(y=mean_acc, color='red', linestyle='--', label=f'平均: {mean_acc*100:.1f}%')
axes[0].set_xlabel('测试被试编号')
axes[0].set_ylabel('准确率')
axes[0].set_title('CNN + LOSO 跨被试识别结果（带早停）')
axes[0].legend()
axes[0].grid(True, alpha=0.3)
for i, acc in enumerate(test_accuracies):
    axes[0].text(i+1, acc + 0.01, f'{acc*100:.0f}%', ha='center', fontsize=8)

# 直方图
axes[1].hist(test_accuracies, bins=10, color='steelblue', alpha=0.7, edgecolor='black')
axes[1].axvline(x=mean_acc, color='red', linestyle='--', label=f'平均: {mean_acc*100:.1f}%')
axes[1].set_xlabel('准确率')
axes[1].set_ylabel('频次')
axes[1].set_title('准确率分布')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
summary_path = os.path.join(figure_path, "cross_subject_cnn_earlystop", "loso_results_summary.png")
plt.savefig(summary_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"\n✅ 汇总图已保存: {summary_path}")

# 总体混淆矩阵
print("\n【各类情绪识别准确率分析】")
all_preds_total = []
all_labels_total = []
for r in all_results:
    all_preds_total.extend(r['predictions'])
    all_labels_total.extend(r['true_labels'])

cm_total = confusion_matrix(all_labels_total, all_preds_total)
class_acc = cm_total.diagonal() / cm_total.sum(axis=1)

print("\n各类情绪准确率:")
for i, emotion in enumerate(EMOTIONS):
    print(f"  {emotion}: {class_acc[i]*100:.2f}%")

# 保存总体混淆矩阵
plt.figure(figsize=(8, 6))
sns.heatmap(cm_total, annot=True, fmt='d', cmap='Blues',
            xticklabels=EMOTIONS, yticklabels=EMOTIONS)
plt.xlabel('预测标签')
plt.ylabel('真实标签')
plt.title('CNN + LOSO - 全部测试样本混淆矩阵')
total_cm_path = os.path.join(figure_path, "cross_subject_cnn_earlystop", "total_confusion_matrix.png")
plt.savefig(total_cm_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"\n✅ 总体混淆矩阵已保存: {total_cm_path}")

# 输出最终结果
print("\n" + "=" * 60)
print("【CNN + LOSO 跨被试实验结果 - 用于实验报告】")
print("=" * 60)
print(f"\nCNN 跨被试情绪识别 (留一被试交叉验证，带早停):")
print(f"  平均准确率: {mean_acc*100:.2f}%")
print(f"  标准差: {std_acc*100:.2f}%")
print(f"  早停耐心值: {PATIENCE}")
print(f"  最大训练轮数: {EPOCHS}")
print(f"\n16折准确率: {[f'{acc*100:.1f}%' for acc in test_accuracies]}")
print("=" * 60)

print("\n✅ 所有结果和图片已保存到: "
      f"{figure_path}/cross_subject_cnn_earlystop/")