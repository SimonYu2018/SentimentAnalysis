import os
import numpy
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import logging
from torch.utils.data import TensorDataset, DataLoader,random_split
from torch.nn.utils.rnn import pad_sequence
from gensim.models import Word2Vec
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, recall_score, precision_score,f1_score
from sklearn.utils.class_weight import compute_class_weight #类别权重
from mambapy.mamba import Mamba, MambaConfig
from sklearn.model_selection import StratifiedKFold


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# ========== Step 1: 加载数据 ==========
def load_data(csv_path):
    df = pd.read_csv(csv_path)
    df['comment_processed'] = df['comment_processed'].apply(eval)  # Assumes tokens column is a stringified list
    return df

# ========== Step 2: 构建词表 ==========
def build_vocab(path):
    model = Word2Vec.load(path)
    token_list = model.wv.index_to_key
    vocab = set(word for word in token_list)
    word2idx = {word: idx + 2 for idx, word in enumerate(vocab)}
    word2idx['<pad>'] = 0
    word2idx['<unk>'] = 1
    return word2idx

# ========== Step 3: Encode and pad ==========
def encode(tokens, word2idx):
    return [word2idx.get(token, 1) for token in tokens]  # 1 = <unk>

def prepare_data(df, word2idx):
    #将分词之后的词列表转换为词索引组成的序列
    encoded = [torch.tensor(encode(tokens, word2idx)) for tokens in df['comment_processed']]
    #将所有句子对齐，返回最长[batch_size,max_seq_len]的张量
    padded = pad_sequence(encoded, batch_first=True, padding_value=0)
    labels = torch.tensor(df['label'].values, dtype=torch.long).to(device)
    return padded, labels


def build_embedding_layer(w2v_model_path, word2idx):
    w2v = Word2Vec.load(w2v_model_path)
    embedding_dim = w2v.vector_size
    vocab_size = len(word2idx)

    # 初始化嵌入矩阵
    embedding_matrix = np.zeros((vocab_size, embedding_dim))
    for word, idx in word2idx.items():
        if word in w2v.wv:
            embedding_matrix[idx] = w2v.wv[word]
        else:
            embedding_matrix[idx] = np.random.normal(scale=0.6, size=(embedding_dim,))


    return embedding_matrix

class MambaClassifier(nn.Module):
    def __init__(self,embedding_matrix,  num_classes, freeze=True):
        super(MambaClassifier, self).__init__()
        # 构建嵌入层
        num_embeddings, embed_dim = embedding_matrix.shape
        embedding_layer = nn.Embedding(num_embeddings, embed_dim, padding_idx=word2idx.get('<pad>', 0))
        embedding_layer.weight.data.copy_(torch.tensor(embedding_matrix, dtype=torch.float))
        embedding_layer.weight.requires_grad = not freeze  # 是否冻结词向量
        config = MambaConfig(
            d_model=embedding_layer.embedding_dim,  # 保持一致
            n_layers=4,
        )
        self.embedding = embedding_layer
        self.mamba = Mamba(config)
        self.classifier = nn.Linear(config.d_model, num_classes)

    def forward(self, x):
        # x: [batch_size, seq_len, d_model]
        x = self.embedding(x)  # [batch_size, seq_len, embed_dim]
        mamba_output = self.mamba(x)  # [batch_size, seq_len, d_model]
        # 使用最后一个时间步的输出进行分类
        output = self.classifier(mamba_output[:, -1, :])
        return output

# ========== Step 6: 训练模型并可视化loss ==========
def train_model(model, train_loader, val_loader, out_path,epochs=100, lr=1e-4,  patience=5):
    #基于训练集计算权重参数

    class_weights = compute_class_weight('balanced', classes=numpy.array([0,1,2]), y= df['label'].values)
    weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(device)

    criterion = nn.CrossEntropyLoss().to(device)
    # 模型精度减半
    model.half()
    #L2正则化
    optimizer = optim.Adam(model.parameters(), lr=lr,weight_decay=1e-5)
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
        val_loss_history.append(avg_val_loss)
        acc = accuracy_score(all_targets, all_preds)
        recall = recall_score(all_targets, all_preds, average='macro')
        precision = precision_score(all_targets, all_preds, average='macro')
        f1_s =f1_score(all_targets, all_preds, average='macro')
        precision_history.append(precision)
        recall_history.append(recall)
        f1_s_history.append(f1_s)

        print(f"Epoch {epoch + 1}, Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, Acc: {acc:.4f},"
              f" Precision: {precision:.4f}, Recall: {recall:.4f},F-score: {f1_s:.4f}")

        # Early Stopping
        if f1_s > best_f1_score:
            best_f1_score = f1_s
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping triggered.")
                torch.save(model.state_dict(), out_path+'mamba_model.pt')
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
    plt.savefig(out_path+'1.png')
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
    plt.savefig(out_path+'2.png')
    # plt.show()


    plt.figure(figsize=(8, 5))
    plt.plot(range(1, train_epochs), f1_s_history,marker='o', label='Train Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.title('F1-score')
    plt.grid(True)
    #自动调整子图间距
    plt.tight_layout()
    plt.savefig(out_path+'3.png')
    # plt.show()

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
    csv_path = '../DataSet2/data2.csv'
    w2v_path = '../WordEmbedding/word2Vector/word2vec_cbow_200.model'
    out_path = 'GMamba/'

    df = load_data(csv_path)
    # print("标签分布：\n", df['label'].value_counts())
    #构建词表索引
    word2idx = build_vocab(w2v_path)
    # print('索引表长度',len(word2idx))
    padded, labels = prepare_data(df, word2idx)
    embedding_matrix = build_embedding_layer(w2v_path, word2idx)

    # 划分训练集和验证集（8:2）
    total_size = len(padded)
    train_size = int(0.8 * total_size)
    val_size = total_size - train_size
    dataset = TensorDataset(padded, labels)
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32)

    model = MambaClassifier(embedding_matrix,  3)
    #开启日志
    setup_logger(out_path+"/train_log.txt")
    train_model(model, train_loader, val_loader,out_path)


