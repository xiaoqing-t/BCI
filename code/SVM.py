"""
被试依赖情绪识别 - SVM模型
"""
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import time

# 设置数据路径
data_path = r"D:\obsidian笔记\zyz的obsidian仓库\大二下\脑机接口理论与实训\作业\EEG_emotion_recognition\data\dataset"

def load_subject_data(data_path, subject_id):
    """加载单个被试的数据"""
    file_path = f"{data_path}\\{subject_id}.npz"
    data = np.load(file_path)
    
    train_data = data['train_data']
    train_label = data['train_label'].flatten()
    test_data = data['test_data']
    test_label = data['test_label'].flatten()
    
    return train_data, train_label, test_data, test_label

def train_and_evaluate_svm(train_data, train_label, test_data, test_label):
    """训练SVM并评估"""
    # 标准化
    scaler = StandardScaler()
    train_data_scaled = scaler.fit_transform(train_data)
    test_data_scaled = scaler.transform(test_data)
    
    # 训练SVM（使用RBF核）
    svm = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
    svm.fit(train_data_scaled, train_label)
    
    # 预测
    pred = svm.predict(test_data_scaled)
    acc = accuracy_score(test_label, pred)
    
    return acc

# 主程序
print("=" * 60)
print("被试依赖情绪识别 - SVM模型")
print("=" * 60)

accuracies = []
results = []

for sub in range(1, 17):
    print(f"\n正在处理 Subject {sub:02d}...")
    
    # 加载数据
    train_data, train_label, test_data, test_label = load_subject_data(data_path, sub)
    
    # 训练和评估
    start_time = time.time()
    acc = train_and_evaluate_svm(train_data, train_label, test_data, test_label)
    elapsed_time = time.time() - start_time
    
    accuracies.append(acc)
    results.append((sub, acc))
    
    print(f"  Subject {sub:02d} 准确率: {acc:.4f} ({acc*100:.2f}%), 耗时: {elapsed_time:.2f}s")

# 统计结果
print("\n" + "=" * 60)
print("SVM 实验结果汇总")
print("=" * 60)

for sub, acc in results:
    print(f"Subject {sub:02d}: {acc:.4f} ({acc*100:.2f}%)")

print("\n" + "-" * 40)
print(f"平均准确率: {np.mean(accuracies):.4f} ({np.mean(accuracies)*100:.2f}%)")
print(f"标准差: {np.std(accuracies):.4f} ({np.std(accuracies)*100:.2f}%)")
print(f"最高准确率: {np.max(accuracies):.4f}")
print(f"最低准确率: {np.min(accuracies):.4f}")
print("=" * 60)