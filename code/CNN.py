"""
被试依赖情绪识别 - CNN模型
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import time

# 设置数据路径
data_path = r"D:\obsidian笔记\zyz的obsidian仓库\大二下\脑机接口理论与实训\作业\EEG_emotion_recognition\data\dataset"
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

class EmotionCNN(nn.Module):
    """CNN模型，将310维特征重塑为62×5的2D特征图"""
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

def load_subject_data(data_path, subject_id):
    """加载单个被试的数据"""
    file_path = f"{data_path}\\{subject_id}.npz"
    data = np.load(file_path)
    
    train_data = data['train_data']
    train_label = data['train_label'].flatten()
    test_data = data['test_data']
    test_label = data['test_label'].flatten()
    
    return train_data, train_label, test_data, test_label

def train_cnn(model, train_loader, val_loader, epochs=100, lr=0.001):
    """训练CNN模型"""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    best_acc = 0
    for epoch in range(epochs):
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
        correct = 0
        total = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                output = model(batch_x)
                _, pred = torch.max(output, 1)
                correct += (pred == batch_y).sum().item()
                total += batch_y.size(0)
        acc = correct / total
        scheduler.step()
        
        if acc > best_acc:
            best_acc = acc
        
        # 打印进度
        if (epoch + 1) % 20 == 0:
            print(f"    Epoch {epoch+1}/{epochs}, Val Acc: {acc:.4f}")
    
    return best_acc

# 主程序
print("=" * 60)
print("被试依赖情绪识别 - CNN模型")
print("=" * 60)

cnn_accuracies = []

for sub in range(1, 17):
    print(f"\n正在处理 Subject {sub:02d}...")
    
    # 加载数据
    train_data, train_label, test_data, test_label = load_subject_data(data_path, sub)
    
    # 标准化
    scaler = StandardScaler()
    train_data = scaler.fit_transform(train_data)
    test_data = scaler.transform(test_data)
    
    # 划分训练集和验证集
    val_size = int(0.2 * len(train_data))
    indices = np.random.permutation(len(train_data))
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]
    
    train_dataset = TensorDataset(torch.FloatTensor(train_data[train_indices]), 
                                  torch.LongTensor(train_label[train_indices]))
    val_dataset = TensorDataset(torch.FloatTensor(train_data[val_indices]), 
                                torch.LongTensor(train_label[val_indices]))
    test_dataset = TensorDataset(torch.FloatTensor(test_data), 
                                 torch.LongTensor(test_label))
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64)
    
    # 创建模型
    model = EmotionCNN().to(device)
    
    # 训练
    start_time = time.time()
    acc = train_cnn(model, train_loader, val_loader)
    elapsed_time = time.time() - start_time
    
    cnn_accuracies.append(acc)
    print(f"  Subject {sub:02d} 准确率: {acc:.4f} ({acc*100:.2f}%), 耗时: {elapsed_time:.2f}s")

# 统计结果
print("\n" + "=" * 60)
print("CNN 实验结果汇总")
print("=" * 60)
print(f"平均准确率: {np.mean(cnn_accuracies):.4f} ({np.mean(cnn_accuracies)*100:.2f}%)")
print(f"标准差: {np.std(cnn_accuracies):.4f} ({np.std(cnn_accuracies)*100:.2f}%)")
print(f"最高准确率: {np.max(cnn_accuracies):.4f}")
print(f"最低准确率: {np.min(cnn_accuracies):.4f}")
print("=" * 60)