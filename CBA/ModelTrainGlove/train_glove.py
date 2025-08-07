import numpy
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import yaml
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import TensorDataset, DataLoader
import pickle
from gensim.models import KeyedVectors
from model import LSTMClassifier,BiLSTMClassifier,BiLSTMAttentionClassifier,MultiCnnBiLSTMAttentionClassifier,TransformerClassifier,MambaClassifier,BiGRUClassifier
import seaborn as sns
import os
import logging
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, recall_score, precision_score,f1_score,confusion_matrix
from sklearn.utils.class_weight import compute_class_weight #类别权重



device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
plt.rcParams['font.family'] = 'SimHei'  # 或 'Microsoft YaHei'
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
# ========== Step 1: 加载数据 ==========
def load_data(csv_path):
    df = pd.read_csv(csv_path,encoding=config['data']['encoding'])
    df['comment_processed'] = df['comment_processed'].apply(eval)  # Assumes tokens column is a stringified list
    return df

# ========== Step 2: 构建词表 ==========
def build_vocab(path):
    model = KeyedVectors.load_word2vec_format(path, binary=False, no_header=True)
    word2idx = {}
    for idx, word in enumerate(model.index_to_key):
        word2idx[word] = idx
    # 添加特殊符号
    word2idx['<pad>'] = len(word2idx)
    word2idx['<unk>'] = len(word2idx)
    return word2idx

# ========== Step 3: Encode and pad ==========
def encode(tokens, word2idx):
    index =[]
    for token in tokens:
        i =word2idx.get(token)
        if(i!=None):
            index.append(i)
        else:
            index.append(word2idx.get('<unk>'))
    # return [word2idx.get(token) for token in tokens]
    return index

def prepare_data(df, word2idx):
    #将分词之后的词列表转换为词索引组成的序列
    encoded = [torch.tensor(encode(tokens, word2idx)) for tokens in df['comment_processed']]
    #将所有句子对齐，返回最长[batch_size,max_seq_len]的张量
    pad_value =word2idx.get('<pad>')
    padded = pad_sequence(encoded, batch_first=True, padding_value=pad_value) #填充未知值在索引表中为倒数第二个
    labels = torch.tensor(df['label'].values, dtype=torch.long).to(device)
    return padded, labels

# ========== Step 4: 加载预训练词向量 ==========
def load_pretrained_embeddings(path, word2idx):
    model = KeyedVectors.load_word2vec_format(path, binary=False, no_header=True)
    embedding_dim = model.vector_size
    #初始话矩阵维度，词汇表大小*向量维度
    embedding_matrix = np.zeros((len(word2idx), embedding_dim))

    for word, idx in word2idx.items():
        if word in model.key_to_index:
            embedding_matrix[idx] = model[word]
        else:#用正态分布随机初始化一个向量
            embedding_matrix[idx] = np.random.normal(scale=0.6, size=(embedding_dim,))
    return embedding_matrix
# 保存词标和词向量矩阵
def save_vocab_and_embeddings(word2idx, embedding_matrix, save_dir='./'):
    # 保存词表
    with open(f'{save_dir}/word2idx.pkl', 'wb') as f:
        pickle.dump(word2idx, f)

    # 保存嵌入矩阵
    np.save(f'{save_dir}/embedding_matrix.npy', embedding_matrix)
    print("词表和嵌入矩阵已保存")

# ========== Step 6: 训练模型并可视化loss ==========
def train_model(model, train_loader, val_loader, out_path,config):
    #参数
    epochs = config['train_arg']['epochs']
    lr = config['train_arg']['learning_rate']
    patience = config['train_arg']['patience']
    label_smoothing = config['train_arg']['label_smoothing']
    weight_decay = config['train_arg']['weight_decay']
    lr_scheduler_patience = config['train_arg']['lr_scheduler_patience']
    min_lr = config['train_arg']['lr_min']
    #基于训练集计算权重参数
    class_weights = compute_class_weight('balanced', classes=numpy.array([0,1,2]), y= train_df['label'].values)
    weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(device)

    criterion = nn.CrossEntropyLoss(weight=weights_tensor).to(device)
    #L2正则化
    optimizer = optim.Adam(model.parameters(), lr=lr,weight_decay=weight_decay) #weight_decay作用于梯度更新
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau( #动态调整学习率
        optimizer,
        mode='min',  # 监控目标（'min'表示越小越好，如val_loss； 'max'为越大越好）
        factor=0.5,  # 每次降低多少倍
        patience=lr_scheduler_patience,  # 等待多少轮无提升才降
        min_lr=min_lr,  # 最低学习率
        verbose=True
    )
    model.to(device)
    train_loss_history = []
    val_loss_history = []
    precision_history = []
    recall_history = []
    f1_s_history = []
    #设置一个无限大的损失值
    best_f1_score = float('0')
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for train_x, train_y in train_loader:
            train_x, train_y = train_x.to(device), train_y.to(device)
            logits = model(train_x)
            loss = criterion(logits, train_y)
            #清零梯度，反星星传播，参数更新
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            # print(loss.item())
        avg_train_loss = total_loss / len(train_loader)
        train_loss_history.append(avg_train_loss)


        #测试
        model.eval()
        val_loss = 0
        all_preds = []
        all_targets = []
        with torch.no_grad():
            for val_x, val_y in val_loader:
                val_x, val_y = val_x.to(device), val_y.to(device)
                val_logits = model(val_x)
                val_loss += criterion(val_logits, val_y).item()
                preds = torch.argmax(val_logits, dim=1)
                all_preds.extend(preds.tolist())
                all_targets.extend(val_y.tolist())
        avg_val_loss = val_loss / len(val_loader)
        # 调用scheduler.step()
        # scheduler.step(avg_val_loss)
        # print(f"Current lr: {optimizer.param_groups[0]['lr']}")
        val_loss_history.append(avg_val_loss)
        acc = accuracy_score(all_targets, all_preds)
        recall = recall_score(all_targets, all_preds, average='macro')
        precision = precision_score(all_targets, all_preds, average='macro')
        f1_s =f1_score(all_targets, all_preds, average='macro')
        precision_history.append(precision)
        recall_history.append(recall)
        f1_s_history.append(f1_s)

        logging.info(f"Epoch {epoch + 1}, Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, Acc: {acc:.4f},"
              f" Precision: {precision:.4f}, Recall: {recall:.4f},F-score: {f1_s:.4f}")

        # Early Stopping
        if f1_s > best_f1_score:
            best_f1_score = f1_s
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping triggered.")
                save_model_name = config['output']['save_model_name']
                torch.save(model.state_dict(), out_path+'/'+save_model_name)
                print(f"模型已保存至: {out_path}")
                break


    train_epochs = len(train_loss_history)+1
    torch.cuda.empty_cache()
    # 绘制训练与验证损失曲线
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, train_epochs), train_loss_history, marker='o', label='Train Loss')
    plt.plot(range(1, train_epochs), val_loss_history, marker='x', label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training & Validation Loss Curve')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path+'/1.png')
    # plt.show()


    plt.figure(figsize=(8, 5))
    plt.plot(range(1, train_epochs), precision_history, marker='o', label='Precision')
    plt.plot(range(1, train_epochs), recall_history, marker='o', label='Recall')
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.title('Precision & Recall')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path+'/2.png')
    # plt.show()


    plt.figure(figsize=(8, 5))
    plt.plot(range(1, train_epochs), f1_s_history,marker='o', label='Train Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.title('F1-score')
    plt.grid(True)
    #自动调整子图间距
    plt.tight_layout()
    plt.savefig(out_path+'/3.png')
    # plt.show()

    # === 绘制最终验证集的混淆矩阵 ===
    cm = confusion_matrix(all_targets, all_preds)
    class_names = ['消极', '中性', '积极']  # 根据你的标签顺序自定义

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(out_path + '/confusion_matrix.png')

#保存日志
def setup_logger(log_path):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_path, mode='w', encoding='utf-8'),
            logging.StreamHandler()  # 同时输出到控制台
        ]
    )


# ========== Main entry ==========
if __name__ == '__main__':
    model_map = {
        "GBiLSTM": BiLSTMClassifier,
        "GBA": BiLSTMAttentionClassifier,
        "GCBA": MultiCnnBiLSTMAttentionClassifier,
        "GTransformer": TransformerClassifier,
        "GMamba": MambaClassifier,
        "GBiGRU":BiGRUClassifier
    }
    #读取配置文件来获取参数
    with open("config.yaml", 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    train_path = config["data"]["train_path"]
    val_path = config["data"]["valid_path"]
    glove_path = config["embedding"]['path']
    out_path = config["output"]["path"]



    #构建词表索引
    word2idx = build_vocab(glove_path)
    embedding_matrix = load_pretrained_embeddings(glove_path, word2idx)

    batch_size = config['train_arg']['batch_size']
    #加载训练数据
    train_df = load_data(train_path)
    # print("标签分布：\n", df['label'].value_counts())
    train_padded, train_labels = prepare_data(train_df, word2idx)
    train_dataset = TensorDataset(train_padded, train_labels)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # 加载验证数据
    val_df = load_data(val_path)
    val_padded, val_labels = prepare_data(val_df, word2idx)
    val_dataset = TensorDataset(val_padded, val_labels)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    model_type = config["bert-base-chinese"]
    if model_type not in model_map:
        raise ValueError(f"模型类型 {model_type} 不被支持，请检查 config.yaml")
    # 创建模型实例
    model_class = model_map[model_type]
    model = model_class(embedding_matrix)
    #开启日志
    setup_logger(out_path+"/train_log.txt")
    train_model(model, train_loader, val_loader, out_path,config)
    #保存词汇表和嵌入层向量
    save_vocab_and_embeddings(word2idx, embedding_matrix, save_dir=out_path)




