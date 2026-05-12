"""
检查MLP训练过程 - 查看是否过拟合
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

data_path = r"D:\obsidian笔记\zyz的obsidian仓库\大二下\脑机接口理论与实训\作业\EEG_emotion_recognition\data\dataset"
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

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

# 针对subject 1详细分析
sub = 1
file_path = f"{data_path}\\{sub}.npz"
data = np.load(file_path)

train_data = data['train_data']
train_label = data['train_label'].flatten()
test_data = data['test_data']
test_label = data['test_label'].flatten()

# 标准化
scaler = StandardScaler()
train_data_scaled = scaler.fit_transform(train_data)
test_data_scaled = scaler.transform(test_data)

# 划分训练集和验证集
val_size = int(0.2 * len(train_data_scaled))
indices = np.random.permutation(len(train_data_scaled))
val_indices = indices[:val_size]
train_indices = indices[val_size:]

train_dataset = TensorDataset(torch.FloatTensor(train_data_scaled[train_indices]), 
                              torch.LongTensor(train_label[train_indices]))
val_dataset = TensorDataset(torch.FloatTensor(train_data_scaled[val_indices]), 
                            torch.LongTensor(train_label[val_indices]))
test_dataset = TensorDataset(torch.FloatTensor(test_data_scaled), 
                             torch.LongTensor(test_label))

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64)

model = MLP().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

train_losses = []
val_accs = []
test_accs = []

for epoch in range(100):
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
    train_losses.append(epoch_loss / len(train_loader))
    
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
    val_accs.append(val_acc)
    
    # 测试（每10个epoch记录一次）
    if (epoch + 1) % 10 == 0:
        with torch.no_grad():
            test_tensor = torch.FloatTensor(test_data_scaled).to(device)
            test_output = model(test_tensor)
            _, test_pred = torch.max(test_output, 1)
            test_acc = (test_pred.cpu().numpy() == test_label).mean()
            test_accs.append((epoch, test_acc))
        print(f"Epoch {epoch+1}: Val Acc={val_acc:.4f}, Test Acc={test_acc:.4f}")

# 绘制训练曲线
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(train_losses)
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].set_title('Training Loss')
axes[0].grid(True)

axes[1].plot(val_accs, label='Validation Accuracy')
epochs, test_accs_vals = zip(*test_accs)
axes[1].plot(epochs, test_accs_vals, 'r-o', label='Test Accuracy')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Accuracy')
axes[1].set_title('Accuracy Curves')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig('training_curve_sub1.png', dpi=150)
plt.show()

print(f"\n最终验证准确率: {val_accs[-1]:.4f}")
print(f"最终测试准确率: {test_accs[-1][1]:.4f}")
print(f"差距: {val_accs[-1] - test_accs[-1][1]:.4f}")