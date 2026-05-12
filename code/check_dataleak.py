"""
检查训练集和测试集是否存在数据泄露
"""
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

data_path = r"D:\obsidian笔记\zyz的obsidian仓库\大二下\脑机接口理论与实训\作业\EEG_emotion_recognition\data\dataset"

def check_data_leakage(subject_id):
    file_path = f"{data_path}\\{subject_id}.npz"
    data = np.load(file_path)
    
    train_data = data['train_data']
    test_data = data['test_data']
    
    # 检查是否有完全相同的样本
    for i, test_sample in enumerate(test_data[:10]):  # 检查前10个测试样本
        for j, train_sample in enumerate(train_data):
            if np.array_equal(test_sample, train_sample):
                print(f"  警告：测试样本{i} 与 训练样本{j} 完全相同！")
                return True
    
    # 计算相似度分布
    from sklearn.metrics.pairwise import cosine_similarity
    sim_matrix = cosine_similarity(test_data[:100], train_data[:100])
    max_sim = np.max(sim_matrix)
    mean_sim = np.mean(sim_matrix)
    
    print(f"  最大余弦相似度: {max_sim:.4f}")
    print(f"  平均余弦相似度: {mean_sim:.4f}")
    
    if max_sim > 0.99:
        print("  ⚠️ 存在高度相似的样本，可能有数据泄露")
    
    return False

print("检查数据泄露:")
for sub in range(1, 4):
    print(f"\nSubject {sub}:")
    check_data_leakage(sub)