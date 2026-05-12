"""
被试依赖情绪识别 - SVM模型
"""
import numpy as np
from sklearn.svm import SVC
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
os.makedirs(os.path.join(figure_path, "svm"), exist_ok=True)

# 情绪标签
EMOTIONS = ['厌恶', '恐惧', '悲伤', '中性', '开心']

def load_subject_data(data_path, subject_id):
    """加载单个被试的数据"""
    file_path = f"{data_path}\\{subject_id}.npz"
    data = np.load(file_path)
    
    train_data = data['train_data']
    train_label = data['train_label'].flatten()
    test_data = data['test_data']
    test_label = data['test_label'].flatten()
    
    return train_data, train_label, test_data, test_label

def train_and_evaluate_svm(train_data, train_label, test_data, test_label, C=1.0, kernel='rbf'):
    """训练SVM并评估"""
    # 标准化
    scaler = StandardScaler()
    train_data_scaled = scaler.fit_transform(train_data)
    test_data_scaled = scaler.transform(test_data)
    
    # 训练SVM
    svm = SVC(kernel=kernel, C=C, gamma='scale', random_state=42)
    svm.fit(train_data_scaled, train_label)
    
    # 预测
    pred = svm.predict(test_data_scaled)
    acc = accuracy_score(test_label, pred)
    
    return acc, pred, test_label

def plot_confusion_matrix(y_true, y_pred, subject_id, save_path):
    """绘制混淆矩阵"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=EMOTIONS, yticklabels=EMOTIONS)
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.title(f'被试 {subject_id} - SVM 混淆矩阵')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    已保存混淆矩阵: {save_path}")

def plot_all_subjects_results(accuracies, save_path):
    """绘制所有被试结果柱状图"""
    plt.figure(figsize=(14, 6))
    
    subjects = range(1, 17)
    bars = plt.bar(subjects, accuracies, color='steelblue', alpha=0.7)
    
    # 标记平均值线
    mean_acc = np.mean(accuracies)
    plt.axhline(y=mean_acc, color='red', linestyle='--', 
                label=f'平均值: {mean_acc*100:.2f}%')
    
    # 在柱状图上标注数值
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{acc*100:.1f}%', ha='center', va='bottom', fontsize=8)
    
    plt.xlabel('被试编号')
    plt.ylabel('准确率')
    plt.title('SVM 被试依赖情绪识别结果')
    plt.legend()
    plt.ylim(0, 1.1)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    已保存汇总图: {save_path}")

# 主程序
print("=" * 60)
print("被试依赖情绪识别 - SVM模型")
print("=" * 60)

accuracies = []
all_results = []

for sub in range(1, 17):
    print(f"\n{'='*40}")
    print(f"正在处理被试 {sub:02d}")
    print(f"{'='*40}")
    
    # 加载数据
    train_data, train_label, test_data, test_label = load_subject_data(data_path, sub)
    
    print(f"  训练集大小: {len(train_data)}")
    print(f"  测试集大小: {len(test_data)}")
    
    # 训练和评估
    start_time = time.time()
    acc, pred, true_label = train_and_evaluate_svm(train_data, train_label, test_data, test_label)
    elapsed_time = time.time() - start_time
    
    accuracies.append(acc)
    all_results.append({
        'subject': sub,
        'accuracy': acc,
        'predictions': pred,
        'true_labels': true_label,
        'time': elapsed_time
    })
    
    print(f"  准确率: {acc:.4f} ({acc*100:.2f}%)")
    print(f"  耗时: {elapsed_time:.2f}秒")
    
    # 保存混淆矩阵
    cm_path = os.path.join(figure_path, "svm", f"sub{sub:02d}_confusion_matrix.png")
    plot_confusion_matrix(true_label, pred, sub, cm_path)
    
    # 打印分类报告
    print(f"\n  分类报告:")
    print(classification_report(true_label, pred, target_names=EMOTIONS, digits=4))

# 汇总所有被试结果
print("\n" + "=" * 60)
print("SVM 实验结果汇总")
print("=" * 60)

print("\n各被试详细结果:")
print("-" * 50)
print(f"{'被试':<10} {'准确率':<12} {'耗时(秒)':<10}")
print("-" * 50)
for r in all_results:
    print(f"被试 {r['subject']:02d}      {r['accuracy']*100:>6.2f}%      {r['time']:>6.2f}")

print("-" * 50)

mean_acc = np.mean(accuracies)
std_acc = np.std(accuracies)

print(f"\n平均准确率: {mean_acc:.4f} ({mean_acc*100:.2f}%)")
print(f"标准差: {std_acc:.4f} ({std_acc*100:.2f}%)")
print(f"最高准确率: {np.max(accuracies):.4f} ({np.max(accuracies)*100:.2f}%)")
print(f"最低准确率: {np.min(accuracies):.4f} ({np.min(accuracies)*100:.2f}%)")

# 保存汇总柱状图
summary_path = os.path.join(figure_path, "svm", "all_subjects_summary.png")
plot_all_subjects_results(accuracies, summary_path)

# 绘制准确率分布直方图
plt.figure(figsize=(10, 5))
plt.hist(accuracies, bins=10, color='steelblue', alpha=0.7, edgecolor='black')
plt.axvline(x=mean_acc, color='red', linestyle='--', label=f'平均值: {mean_acc*100:.1f}%')
plt.xlabel('准确率')
plt.ylabel('被试数量')
plt.title('SVM 准确率分布')
plt.legend()
plt.grid(True, alpha=0.3)

hist_path = os.path.join(figure_path, "svm", "accuracy_distribution.png")
plt.savefig(hist_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"\n已保存准确率分布图: {hist_path}")

print("\n" + "=" * 60)
print(f"✅ 所有结果和图片已保存到: {figure_path}/svm/")
print("=" * 60)

# 输出最终结果汇总（方便复制到实验报告）
print("\n" + "=" * 60)
print("【实验结果汇总 - 用于实验报告】")
print("=" * 60)
print(f"\nSVM 被试依赖情绪识别:")
print(f"  平均准确率: {mean_acc*100:.2f}%")
print(f"  标准差: {std_acc*100:.2f}%")
print(f"  16个被试准确率: {[f'{acc*100:.1f}%' for acc in accuracies]}")
print("=" * 60)