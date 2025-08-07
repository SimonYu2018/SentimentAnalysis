import pandas as pd
import torch
import numpy as np
import yaml
import pickle
import jieba
import seaborn as sns
import matplotlib.pyplot as plt
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import TensorDataset, DataLoader
from model import LSTMClassifier,BiLSTMClassifier,BiLSTMAttentionClassifier,MultiCnnBiLSTMAttentionClassifier,TransformerClassifier,MambaClassifier,BiGRUClassifier
from sklearn.metrics import accuracy_score, recall_score, precision_score,f1_score,confusion_matrix

plt.rcParams['font.family'] = 'SimHei'  # 或 'Microsoft YaHei'
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def load_data(csv_path):
    df = pd.read_csv(csv_path)
    df['comment_processed'] = df['comment_processed'].apply(eval)  # Assumes tokens column is a stringified list
    return df

def load_vocab_and_embeddings(load_dir='./'):
    # 加载词表
    with open(f'{load_dir}/word2idx.pkl', 'rb') as f:
        word2idx = pickle.load(f)

    # 加载嵌入矩阵
    embedding_matrix = np.load(f'{load_dir}/embedding_matrix.npy')
    print("词表和嵌入矩阵已加载")
    return word2idx, embedding_matrix


def encode(tokens, word2idx):
    return [word2idx.get(token, 0) for token in tokens]

def prepare_data(df, word2idx):
    #将分词之后的词列表转换为词索引组成的序列
    encoded = [torch.tensor(encode(tokens, word2idx)) for tokens in df['comment_processed']]
    #将所有句子对齐，返回最长[batch_size,max_seq_len]的张量
    pad_value =word2idx.get('<pad>')
    padded = pad_sequence(encoded, batch_first=True, padding_value=pad_value) #填充未知值在索引表中为倒数第二个
    labels = torch.tensor(df['label'].values, dtype=torch.long).to(device)
    return padded, labels

def predict(model, sentence_tokens, word2idx):
    indices = [word2idx.get(w, 1) for w in sentence_tokens]
    input_tensor = torch.tensor(indices).unsqueeze(0).to(device)
    print('索引表',input_tensor)
    with torch.no_grad():
        output = model(input_tensor)
        print('输出',output)
        pred = torch.argmax(output, dim=1).item() #张量转换为数字
        label_map = {0: '消极', 1: '中性', 2: '积极'}
    return label_map[pred]

def load_model(model_class,embedding_matrix, config):
    model_path = config['output']['path']
    model_name = config['output']['save_model_name']
    model = model_class(embedding_matrix)
    model.load_state_dict(torch.load(model_path+'/'+model_name,map_location=device))
    model.cuda(device)
    print("模型已加载：")
    return model

def sentence_test(model, word2idx,test_samples):
    for sample in test_samples:
        seg = list(jieba.cut(sample))
        result = predict(model, seg, word2idx)
        print(f"输入：{' '.join(seg)} => 预测类别：{result}")

def analyze_model(model,test_loader,out_path,config):
    # 测试
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for val_x, val_y in test_loader:
            val_x, val_y = val_x.to(device), val_y.to(device)
            test_logits = model(val_x)
            preds = torch.argmax(test_logits, dim=1)
            all_preds.extend(preds.tolist())
            all_targets.extend(val_y.tolist())

    acc = accuracy_score(all_targets, all_preds)
    recall = recall_score(all_targets, all_preds, average='macro')
    precision = precision_score(all_targets, all_preds, average='macro')
    f1_s = f1_score(all_targets, all_preds, average='macro')

    print(f"{config['model']}Model:Acc: {acc:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f},F-score: {f1_s:.4f}")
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
    plt.savefig(out_path + '/'+config['model']+'_confusion_matrix.png')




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
    test_path = config['data']['test_path']
    model_type = config["model"]
    if model_type not in model_map:
        raise ValueError(f"模型类型 {model_type} 不被支持，请检查 config.yaml")
    # 创建模型实例
    model_class = model_map[model_type]
    out_path = config['test_out']
    #构建嵌入层和加载模型，嵌入层路径为模型训练的输出路径
    load_dir = config['output']['path']
    word2idx, embedding_matrix = load_vocab_and_embeddings(load_dir=load_dir)
    model = load_model(model_class,embedding_matrix, config)


    # # 单句测试模型
    # # 设置自定义教育表
    # jieba.load_userdict("../DataClean/div_dic.txt")
    # #测试简单句子
    # test_samples = [
    #     '这门课程非常好推荐',
    #     '内容枯燥讲解太快',
    #     '作业安排很合理',
    #     '节奏快听不懂',
    #     '没有炫酷的特技，没有故弄的幽默，一门逻辑严密的思想课程更精彩'
    #     ,'明明看过了还不亮?'
    # ]
    # sentence_test(model, word2idx,test_samples)

    #加载测试集
    df = load_data(test_path)
    #测试集数据转换
    padded, labels = prepare_data(df,word2idx)
    #测试集加载到模型的格式
    test_dataset = TensorDataset(padded, labels)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    #测试模型性能
    analyze_model(model,test_loader,out_path,config)

