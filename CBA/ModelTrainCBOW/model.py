import torch
import torch.nn as nn
import torch.nn.functional as F
from mambapy.mamba import Mamba, MambaConfig
# 模型1：========== 定义LSTM模型 ==========
class LSTMClassifier(nn.Module):
    def __init__(self, embedding_matrix, hidden_dim=256, output_dim=3, dropout=0.5):
        super(LSTMClassifier, self).__init__()
        num_embeddings, embed_dim = embedding_matrix.shape
        #将每个词的索引映射为其词向量
        self.embedding = nn.Embedding(num_embeddings, embed_dim, padding_idx=0)
        #将Word2Vec的词向量拷贝进embedding层
        self.embedding.weight.data.copy_(torch.from_numpy(embedding_matrix).type(torch.float32))
        #表示可以继续微调词向量
        self.embedding.weight.requires_grad = True
        # print('词嵌入层')
        # print(self.embedding.weight.data)
        # print(self.embedding.weight.data.shape)
        self.lstm = nn.LSTM(embed_dim, hidden_dim,
                            num_layers=3,
                            batch_first=True,
                            dropout=dropout)
        # 卷积层
        self.pooling = nn.AdaptiveMaxPool1d(1)  # 自动适配所有序列长度
        #全连接层，接受LSTM的最后隐藏状态
        self.fc = nn.Linear(hidden_dim+embed_dim, out_features=output_dim)

    def forward(self, x):
        embed = self.embedding(x)  # 输出为[batchsize, seqlen, embed_size] 标准RNN网络的输入

        lstm_out, _ = self.lstm(embed)  # lstm_out的shape:[batch_size, seq_len, hidden_size]

        combined  = torch.cat((embed, lstm_out), 2)  # 这里解析全连接层输入大小为 [batch, seq_len, embed_dim + hidden_dim]

        combined = F.relu(combined)  # 经过relu层，增加非线性表达能力

        combined = combined.permute(0, 2, 1)  # 交换维度   [batch, embed_dim + hidden_dim, seq_len]

        pooled = self.pooling(combined).squeeze(-1)  # 转化为2维tensor [batch, embed_dim + hidden_dim]
        out = self.fc(pooled) # [batch, output_dim]
        return out
# 模型2：========== 定义CNN+bilstm模型 ==========
class MultiCnnBiLSTMClassifier(nn.Module):
    def __init__(self, embedding_matrix, hidden_dim=128, output_dim=3, dropout=0.5,
                 num_filters=128, kernel_sizes=[3, 5, 7]):
        super(MultiCnnBiLSTMClassifier, self).__init__()
        num_embeddings, embed_dim = embedding_matrix.shape

        # 嵌入层
        self.embedding = nn.Embedding(num_embeddings, embed_dim, padding_idx=0)
        self.embedding.weight.data.copy_(torch.from_numpy(embedding_matrix).type(torch.float32))
        self.embedding.weight.requires_grad = True

        # 多通道CNN
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels=embed_dim,
                      out_channels=num_filters,
                      kernel_size=k,
                      padding=k // 2)
            for k in kernel_sizes
        ])

        cnn_out_dim = num_filters * len(kernel_sizes)
        self.bilstm = nn.LSTM(input_size=cnn_out_dim,
                              hidden_size=hidden_dim,
                              num_layers=2,
                              batch_first=True,
                              bidirectional=True)

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self, x):
        # x: [batch, seq_len]

        embedded = self.embedding(x)           # [batch, seq_len, embed_dim]
        conv_input = embedded.permute(0, 2, 1) # [batch, embed_dim, seq_len]

        # 多通道卷积
        conv_outs = [F.relu(conv(conv_input)).permute(0, 2, 1) for conv in self.convs]  # [batch, seq_len, num_filters]
        cnn_out = torch.cat(conv_outs, dim=2)  # [batch, seq_len, num_filters * len(kernel_sizes)]

        # BiLSTM
        lstm_out, (h_n, c_n) = self.bilstm(cnn_out)  # [batch, seq_len, hidden_dim*2]

        # 取最后时刻的正反向hidden拼接
        # h_n: [num_layers*2, batch, hidden_dim]
        last_forward = h_n[-2]   # 最后一层正向
        last_backward = h_n[-1]  # 最后一层反向
        bilstm_out = torch.cat([last_forward, last_backward], dim=1)  # [batch, hidden_dim*2]

        out = self.dropout(bilstm_out)
        return self.fc(out)
# 模型3：==========  定义BiLSTM模型 ==========
class BiLSTMClassifier(nn.Module):
    def __init__(self, embedding_matrix, hidden_dim=256, output_dim=3, dropout=0.5):
        super(BiLSTMClassifier, self).__init__()
        num_embeddings, embed_dim = embedding_matrix.shape
        #将每个词的索引映射为其词向量
        self.embedding = nn.Embedding(num_embeddings, embed_dim, padding_idx=0)
        #将Word2Vec的词向量拷贝进embedding层
        self.embedding.weight.data.copy_(torch.from_numpy(embedding_matrix).type(torch.float32))
        #表示可以继续微调词向量
        self.embedding.weight.requires_grad = True
        # print('词嵌入层')
        # print(self.embedding.weight.data)
        # print(self.embedding.weight.data.shape)
        self.lstm = nn.LSTM(embed_dim, hidden_dim,
                            num_layers=2,
                            batch_first=True,
                            bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        #全连接层，接受LSTM的最后隐藏状态
        self.fc = nn.Linear(in_features=hidden_dim*2, out_features=output_dim)

    def forward(self, x):
        embedded = self.embedding(x)
        #LSTM 的所有时序向量和最终隐藏状态
        output, (h_n, c_n) = self.lstm(embedded)
        #取最后一个时间步的隐藏状态作为文本表示
        # out = self.dropout(h_n[-1])
        # 拼接双向最后时间步的隐藏状态
        out_forward = h_n[-2, :, :]  # 前向最后一层
        out_backward = h_n[-1, :, :] # 反向最后一层
        out = torch.cat([out_forward, out_backward], dim=1)
        return self.fc(out)


# 模型4：========== 定义biLSTM+attention模型 ==========
class BiLSTMAttentionClassifier(nn.Module):
    def __init__(self, embedding_matrix, hidden_dim=256, output_dim=3, dropout=0.5):
        super(BiLSTMAttentionClassifier, self).__init__()
        num_embeddings, embed_dim = embedding_matrix.shape
        self.embedding = nn.Embedding(num_embeddings, embed_dim, padding_idx=0)
        self.embedding.weight.data.copy_(torch.from_numpy(embedding_matrix).type(torch.float32))
        self.embedding.weight.requires_grad = True

        self.lstm = nn.LSTM(embed_dim, hidden_dim,
                            num_layers=2,
                            batch_first=True,
                            bidirectional=True)

        self.attn_fc = nn.Linear(hidden_dim * 2, 1)  # 注意力机制的打分层
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, output_dim)

    def attention(self, lstm_output):
        # lstm_output: [batch_size, seq_len, hidden_dim*2]
        weights = self.attn_fc(lstm_output)  # [batch_size, seq_len, 1]
        weights = torch.softmax(weights.squeeze(-1), dim=1)  # [batch_size, seq_len]
        weighted_output = torch.bmm(weights.unsqueeze(1), lstm_output).squeeze(1)  # [batch_size, hidden_dim*2]
        return weighted_output

    def forward(self, x):
        embedded = self.embedding(x)  # [batch_size, seq_len, embed_dim]
        lstm_out,_ = self.lstm(embedded)  # [batch_size, seq_len, hidden_dim*2]
        attn_output = self.attention(lstm_out)  # [batch_size, hidden_dim*2]
        out = self.dropout(attn_output)
        return self.fc(out)
# 模型5：========== 定义单通道cnn+biLSTM+attention模型 ==========
class CnnBiLSTMAttentionClassifier(nn.Module):
    def __init__(self, embedding_matrix,hidden_dim=256, output_dim=3, dropout=0.7):
        super(CnnBiLSTMAttentionClassifier, self).__init__()
        num_embeddings, embed_dim = embedding_matrix.shape

        # 嵌入层
        self.embedding = nn.Embedding(num_embeddings, embed_dim, padding_idx=num_embeddings-2)
        self.embedding.weight.data.copy_(torch.from_numpy(embedding_matrix).type(torch.float32))
        self.embedding.weight.requires_grad = True #允许微调嵌入层向量

        # CNN特征提取
        self.conv1d = nn.Conv1d(in_channels=embed_dim, out_channels=128, kernel_size=3, padding=1)
        self.relu = nn.ReLU()

        # BiLSTM
        self.lstm = nn.LSTM(input_size=128,  # 注意，这里改成了CNN输出的通道数
                            hidden_size=hidden_dim,
                            num_layers=2,
                            batch_first=True,
                            bidirectional=True)

        # 注意力机制
        self.attn_fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, output_dim)

    def attention(self, lstm_output):
        # lstm_output: [batch_size, seq_len, hidden_dim*2]
        weights = self.attn_fc(lstm_output)  # [batch_size, seq_len, 1]
        weights = torch.softmax(weights.squeeze(-1), dim=1)  # [batch_size, seq_len]
        weighted_output = torch.bmm(weights.unsqueeze(1), lstm_output).squeeze(1)  # [batch_size, hidden_dim*2]
        return weighted_output

    def forward(self, x):
        embedded = self.embedding(x)  # [batch_size, seq_len, embed_dim]

        # CNN
        conv_input = embedded.permute(0, 2, 1)  # 变成 [batch_size, embed_dim, seq_len] 给Conv1d用
        conv_out = self.relu(self.conv1d(conv_input))  # [batch_size, 128, seq_len]
        conv_out = conv_out.permute(0, 2, 1)  # 变回 [batch_size, seq_len, 128]

        # BiLSTM
        lstm_out, _ = self.lstm(conv_out)

        # BilSTMAttention
        attn_output = self.attention(lstm_out)

        out = self.dropout(attn_output)
        return self.fc(out)

# 模型5：========== 定义多通道cnn+biLSTM+attention模型 ==========
class MultiCnnBiLSTMAttentionClassifier(nn.Module):
    def __init__(self, embedding_matrix, hidden_dim=256, output_dim=3, num_filters=128,
                 kernel_sizes=[3, 5, 7],attn_dim=64,dropout=0.5):
        super(MultiCnnBiLSTMAttentionClassifier, self).__init__()
        num_embeddings, embed_dim = embedding_matrix.shape

        # 嵌入层
        self.embedding = nn.Embedding(num_embeddings, embed_dim, padding_idx=0)
        self.embedding.weight.data.copy_(torch.from_numpy(embedding_matrix).type(torch.float32))
        self.embedding.weight.requires_grad = True

        # ===== 多通道CNN子模块，直接写到主类里 =====
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels=embed_dim, out_channels=num_filters, kernel_size=k, padding=k//2)
            for k in kernel_sizes
        ])

        # BiLSTM
        cnn_out_dim = num_filters * len(kernel_sizes)
        self.lstm = nn.LSTM(input_size=cnn_out_dim,  # 多通道CNN输出的维度
                            hidden_size=hidden_dim,
                            num_layers=2,
                            batch_first=True,
                            bidirectional=True)

        # 注意力机制
        # self.attn_fc = nn.Linear(hidden_dim * 2, 1)
        self.attn_W = nn.Linear(hidden_dim * 2, attn_dim)  # e.g., attn_dim = 64
        self.attn_v = nn.Parameter(torch.randn(attn_dim))  # context vector

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self, x):
        # 嵌入
        embedded = self.embedding(x)  # [batch, seq_len, embed_dim]

        # 多通道CNN
        conv_input = embedded.permute(0, 2, 1)  # [batch, embed_dim, seq_len]
        conv_outs = [F.relu(conv(conv_input)).permute(0, 2, 1) for conv in self.convs]  # 每个卷积核后形状: [batch, seq_len, num_filters]
        cnn_out = torch.cat(conv_outs, dim=2)  # [batch, seq_len, num_filters * len(kernel_sizes)]

        # BiLSTM
        lstm_out, _ = self.lstm(cnn_out)  # [batch, seq_len, hidden_dim*2]

        # Attention
        # weights = self.attn_fc(lstm_out)  # [batch, seq_len, 1]
        # weights = torch.softmax(weights.squeeze(-1), dim=1)  # [batch, seq_len]
        # attn_output = torch.bmm(weights.unsqueeze(1), lstm_out).squeeze(1)  # [batch, hidden_dim*2]

        # Step 1: 计算中间表示 u_t = tanh(W_h * h_t + b)
        u_t = F.relu(self.attn_W(lstm_out)) # [batch, seq_len, attn_dim]
        # Step 2: 计算注意力得分 score = u_t · w
        scores = torch.matmul(u_t, self.attn_v)  # [batch, seq_len], where attn_v is [attn_dim]

        # Step 3: 归一化得到注意力权重 alpha_t
        weights = torch.softmax(scores, dim=1)  # [batch, seq_len]

        # Step 4: 加权求和
        attn_output = torch.bmm(weights.unsqueeze(1), lstm_out).squeeze(1)  # [batch, hidden_dim * 2]

        out = self.dropout(attn_output)
        return self.fc(out)

    def forward_with_attention(self, x):
        embedded = self.embedding(x)  # [1, seq_len, embed_dim]
        # 若有CNN，需添加CNN流程
        if hasattr(self, 'convs'):
            conv_input = embedded.permute(0, 2, 1)
            conv_outs = [F.relu(conv(conv_input)).permute(0, 2, 1) for conv in self.convs]
            cnn_out = torch.cat(conv_outs, dim=2)
            lstm_out, _ = self.lstm(cnn_out)
        else:
            lstm_out, _ = self.lstm(embedded)
        # Attention部分
        # Step 1: 线性 + ReLU 变换
        u = F.relu(self.attn_W(lstm_out))  # [1, seq_len, attn_dim]
        # Step 2: 注意力打分（点积 context vector）
        scores = torch.matmul(u, self.attn_v)  # [1, seq_len]
        # Step 3: Softmax归一化
        weights = torch.softmax(scores, dim=1)  # [1, seq_len]
        # Step 4: 权重加权求和
        attn_output = torch.bmm(weights.unsqueeze(1), lstm_out).squeeze(1)  # [1, hidden_dim*2]

        out = self.dropout(attn_output)
        logits = self.fc(out)
        probs = F.softmax(logits,dim=1)
        preds = torch.argmax(probs,dim=1).cpu().numpy()
        return preds, weights.squeeze().cpu().detach().numpy()

# 模型6：========== 定义transformer模型 ==========
class TransformerClassifier(nn.Module):
    def __init__(self, embedding_matrix, num_heads=4, hidden_dim=256, num_layers=2, output_dim=3, dropout=0.5):
        super(TransformerClassifier, self).__init__()
        vocab_size, embed_dim = embedding_matrix.shape

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.embedding.weight.data.copy_(torch.from_numpy(embedding_matrix).float())
        self.embedding.weight.requires_grad = True  # 关键：允许微调

        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=hidden_dim, dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(embed_dim, output_dim)

    def forward(self, x):
        embedded = self.embedding(x)  # [batch_size, seq_len, embed_dim]
        transformer_out = self.transformer_encoder(embedded)  # [batch_size, seq_len, embed_dim]
        out = transformer_out.mean(dim=1)  # 平均池化代替cls token
        out = self.dropout(out)
        return self.fc(out)

# 模型7：========== 定义mamba模型 ==========
class MambaClassifier(nn.Module):
    def __init__(self,embedding_matrix,  num_classes=3, freeze=True):
        super(MambaClassifier, self).__init__()
        num_embeddings, embed_dim = embedding_matrix.shape
        # 构建嵌入层

        embedding_layer = nn.Embedding(num_embeddings, embed_dim, padding_idx=0)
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
# 模型8：========== 定义BiGRU模型 ==========
class BiGRUClassifier(nn.Module):
    def __init__(self, embedding_matrix, hidden_dim=256, output_dim=3, dropout=0.5, num_layers=2):
        super(BiGRUClassifier, self).__init__()
        num_embeddings, embed_dim = embedding_matrix.shape

        # 嵌入层
        self.embedding = nn.Embedding(num_embeddings, embed_dim, padding_idx=0)
        self.embedding.weight.data.copy_(torch.from_numpy(embedding_matrix).type(torch.float32))
        self.embedding.weight.requires_grad = True

        # 双向GRU
        self.gru = nn.GRU(input_size=embed_dim,  # 输入就是词嵌入维度
                          hidden_size=hidden_dim,
                          num_layers=num_layers,
                          batch_first=True,
                          bidirectional=True)

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, output_dim)

    def forward(self, x):
        # x: [batch, seq_len]
        embedded = self.embedding(x)  # [batch, seq_len, embed_dim]
        gru_out, _ = self.gru(embedded)  # [batch, seq_len, hidden_dim*2]

        # 平均池化输出
        out = self.dropout(torch.mean(gru_out,dim=1))  # [batch, hidden_dim*2] 平均池化
        return self.fc(out)
