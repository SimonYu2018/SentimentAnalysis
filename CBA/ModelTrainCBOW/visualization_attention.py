import torch
import jieba
import numpy as np
import yaml
import pickle

import matplotlib.pyplot as plt
from matplotlib import rcParams
from model import MultiCnnBiLSTMAttentionClassifier

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
rcParams['font.family'] = 'sans-serif'
rcParams['font.sans-serif'] = ['SimSun', 'Times New Roman']  # SimSun为宋体
rcParams['axes.unicode_minus'] = False  # 负号正常显示
def load_model(embedding_matrix, config):
    model_path = config['output']['path']
    model_name = config['output']['save_model_name']
    model = MultiCnnBiLSTMAttentionClassifier(embedding_matrix)
    model.load_state_dict(torch.load(model_path+'/'+model_name))
    model.cuda(device)
    print("模型已加载：")
    return model

def load_vocab_and_embeddings(load_dir='./'):
    # 加载词表
    with open(f'{load_dir}/word2idx.pkl', 'rb') as f:
        word2idx = pickle.load(f)

    # 加载嵌入矩阵
    embedding_matrix = np.load(f'{load_dir}/embedding_matrix.npy')
    print("词表和嵌入矩阵已加载")
    return word2idx, embedding_matrix

def visualize_attention(model, tokens, word2idx):

    model.eval()
    indices = torch.tensor([[word2idx.get(w, 1) for w in tokens]]).to(next(model.parameters()).device)
    with torch.no_grad():
        pred, attn_weights = model.forward_with_attention(indices)
    print('情感极性：',pred[0])
    # 可视化
    plt.figure(figsize=(len(tokens)*0.7, 4))
    plt.bar(range(len(tokens)), attn_weights)
    plt.xticks(range(len(tokens)), tokens, fontproperties='SimHei', rotation=60)
    plt.xlabel("Token")
    plt.ylabel("Attention Weight")

    plt.tight_layout()
    plt.show()
    print("Attention权重（与token对应）:")
    for token, w in zip(tokens, attn_weights):
        print(f"{token}: {w:.3f}")

if __name__ == '__main__':

    #读取配置文件来获取参数
    with open("config.yaml", 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    load_dir = config['output']['path']
    #加载分词信息
    jieba.load_userdict('./div_dic.txt')
    with open('hit_stopwords.txt', 'r', encoding='utf-8') as words:
        stopwords = [i.strip() for i in words]
    word2idx, embedding_matrix = load_vocab_and_embeddings(load_dir=load_dir)

    # sentence = "这门课程内容非常丰富讲解细致收获很大"
    sentence = '老师讲得很认真内容也非常充实但是讲课节奏有点快'
    # sentence = '课程深度略显欠缺且硬件相关内容稍显过时'
    seg = list(jieba.cut(sentence))
    seg = [i for i in seg if not i in stopwords]
    # 创建模型实例
    model = load_model(embedding_matrix, config)
    visualize_attention(model, seg, word2idx)