
import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# ==========  定义cnn+BiLSTM+attention模型 ==========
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









