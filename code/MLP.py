"""
Subject-dependent Emotion Recognition - MLP Model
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

# Set data path
data_path = r"D:\obsidian笔记\zyz的obsidian仓库\大二下\脑机接口理论与实训\作业\EEG_emotion_recognition\data\dataset"

# Set figure save path
figure_path = r"D:\obsidian笔记\zyz的obsidian仓库\大二下\脑机接口理论与实训\作业\EEG_emotion_recognition\report\figures"

# Create folders if not exist
os.makedirs(figure_path, exist_ok=True)
os.makedirs(os.path.join(figure_path, "mlp"), exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
print(f"Figures will be saved to: {figure_path}")

# Emotion labels (English)
EMOTIONS = ['Disgust', 'Fear', 'Sadness', 'Neutral', 'Happiness']

class MLP(nn.Module):
    """Multi-Layer Perceptron Model"""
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

def load_subject_data(data_path, subject_id):
    """Load data for a single subject"""
    file_path = f"{data_path}\\{subject_id}.npz"
    data = np.load(file_path)
    
    train_data = data['train_data']
    train_label = data['train_label'].flatten()
    test_data = data['test_data']
    test_label = data['test_label'].flatten()
    
    return train_data, train_label, test_data, test_label

def train_mlp_with_history(model, train_loader, val_loader, test_loader, epochs=100, lr=0.001, patience=20):
    """Train MLP model with history recording"""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    
    history = {
        'train_loss': [],
        'val_acc': [],
        'test_acc': []
    }
    
    best_val_acc = 0
    best_model_state = None
    patience_counter = 0
    
    for epoch in range(epochs):
        # Training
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
        
        # Validation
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
        
        # Test (record every 5 epochs)
        if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
            with torch.no_grad():
                test_correct = 0
                test_total = 0
                for batch_x, batch_y in test_loader:
                    batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                    output = model(batch_x)
                    _, pred = torch.max(output, 1)
                    test_correct += (pred == batch_y).sum().item()
                    test_total += batch_y.size(0)
                test_acc = test_correct / test_total
                history['test_acc'].append((epoch, test_acc))
        
        scheduler.step(val_acc)
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= patience:
            print(f"    Early stopping at epoch {epoch+1}")
            break
    
    model.load_state_dict(best_model_state)
    return model, history, best_val_acc

def plot_training_curves(history, subject_id, save_path):
    """Plot training curves"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss curve
    axes[0].plot(history['train_loss'], label='Train Loss', color='blue')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title(f'Subject {subject_id} - Training Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    # Accuracy curve
    axes[1].plot(history['val_acc'], label='Validation Accuracy', color='green')
    if history['test_acc']:
        epochs, test_accs = zip(*history['test_acc'])
        axes[1].plot(epochs, test_accs, 'r-o', label='Test Accuracy', markersize=4)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title(f'Subject {subject_id} - Accuracy Curves')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    Saved: {save_path}")

def plot_confusion_matrix(y_true, y_pred, subject_id, save_path):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=EMOTIONS, yticklabels=EMOTIONS)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(f'Subject {subject_id} - Confusion Matrix')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"    Saved: {save_path}")

# Main program
print("=" * 60)
print("Subject-dependent Emotion Recognition - MLP Model")
print("=" * 60)

all_results = []

for sub in range(1, 17):
    print(f"\n{'='*40}")
    print(f"Processing Subject {sub:02d}")
    print(f"{'='*40}")
    
    # Load data
    train_data, train_label, test_data, test_label = load_subject_data(data_path, sub)
    
    # Standardization
    scaler = StandardScaler()
    train_data = scaler.fit_transform(train_data)
    test_data = scaler.transform(test_data)
    
    # Data split: training set (85%) + validation set (15%)
    val_size = int(0.15 * len(train_data))
    
    # Training set: first 85% of time series
    train_data_time = train_data[:-val_size]
    train_label_time = train_label[:-val_size]
    
    # Validation set: last 15% of time series (no temporal overlap)
    val_data_time = train_data[-val_size:]
    val_label_time = train_label[-val_size:]
    
    print(f"  Training set size: {len(train_data_time)} ({len(train_data_time)/len(train_data)*100:.1f}%)")
    print(f"  Validation set size: {len(val_data_time)} ({len(val_data_time)/len(train_data)*100:.1f}%)")
    print(f"  Test set size: {len(test_data)}")
    
    # Create data loaders
    train_dataset = TensorDataset(torch.FloatTensor(train_data_time), 
                                  torch.LongTensor(train_label_time))
    val_dataset = TensorDataset(torch.FloatTensor(val_data_time), 
                                torch.LongTensor(val_label_time))
    test_dataset = TensorDataset(torch.FloatTensor(test_data), 
                                 torch.LongTensor(test_label))
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64)
    test_loader = DataLoader(test_dataset, batch_size=64)
    
    # Create model
    model = MLP().to(device)
    
    # Train
    start_time = time.time()
    model, history, best_val_acc = train_mlp_with_history(model, train_loader, val_loader, test_loader)
    elapsed_time = time.time() - start_time
    
    # Final test evaluation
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
    
    # Save result
    result = {
        'subject': sub,
        'best_val_acc': best_val_acc,
        'test_acc': test_acc,
        'time': elapsed_time
    }
    all_results.append(result)
    
    print(f"\n  ✅ Subject {sub:02d} Results:")
    print(f"     Best Validation Accuracy: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
    print(f"     Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"     Time: {elapsed_time:.2f}s")
    
    # Save figures
    curve_save_path = os.path.join(figure_path, "mlp", f"sub{sub:02d}_curves.png")
    cm_save_path = os.path.join(figure_path, "mlp", f"sub{sub:02d}_confusion_matrix.png")
    
    plot_training_curves(history, sub, curve_save_path)
    plot_confusion_matrix(all_labels, all_preds, sub, cm_save_path)
    
    # Print classification report
    print(f"\n  📊 Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=EMOTIONS, digits=4))

# Summary of all subjects
print("\n" + "=" * 60)
print("MLP Results Summary")
print("=" * 60)

test_accs = [r['test_acc'] for r in all_results]
val_accs = [r['best_val_acc'] for r in all_results]

print("\nDetailed results by subject:")
print("-" * 50)
print(f"{'Subject':<10} {'Val Acc':<12} {'Test Acc':<12} {'Time(s)':<10}")
print("-" * 50)
for r in all_results:
    print(f"Subject {r['subject']:02d}    {r['best_val_acc']*100:>6.2f}%      {r['test_acc']*100:>6.2f}%      {r['time']:>6.2f}")

print("-" * 50)
print(f"\nValidation - Mean Accuracy: {np.mean(val_accs):.4f} ({np.mean(val_accs)*100:.2f}%) ± {np.std(val_accs):.4f}")
print(f"Test - Mean Accuracy: {np.mean(test_accs):.4f} ({np.mean(test_accs)*100:.2f}%) ± {np.std(test_accs):.4f}")
print(f"Max Test Accuracy: {np.max(test_accs):.4f}")
print(f"Min Test Accuracy: {np.min(test_accs):.4f}")

# Plot summary figure
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Test accuracy bar chart
axes[0].bar(range(1, 17), test_accs, color='steelblue', alpha=0.7)
axes[0].axhline(y=np.mean(test_accs), color='red', linestyle='--', label=f'Mean: {np.mean(test_accs)*100:.1f}%')
axes[0].set_xlabel('Subject ID')
axes[0].set_ylabel('Test Accuracy')
axes[0].set_title('MLP - Test Accuracy by Subject')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Validation accuracy bar chart
axes[1].bar(range(1, 17), val_accs, color='green', alpha=0.7)
axes[1].axhline(y=np.mean(val_accs), color='red', linestyle='--', label=f'Mean: {np.mean(val_accs)*100:.1f}%')
axes[1].set_xlabel('Subject ID')
axes[1].set_ylabel('Validation Accuracy')
axes[1].set_title('MLP - Validation Accuracy by Subject')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
summary_path = os.path.join(figure_path, "mlp", "all_subjects_summary.png")
plt.savefig(summary_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"\nSummary figure saved to: {summary_path}")

print("\n" + "=" * 60)
print(f"✅ All results and figures saved to: {figure_path}/mlp/")
print("=" * 60)