import torch
import pickle
import numpy as np
import jieba
import re


def load_vocab_and_embeddings(load_dir='./'):
    #加载分割词表
    jieba.load_userdict(f'{load_dir}/div_dic.txt')
    # 加载词表
    with open(f'{load_dir}/word2idx.pkl', 'rb') as f:
        word2idx = pickle.load(f)

    # 加载嵌入矩阵
    embedding_matrix = np.load(f'{load_dir}/embedding_matrix.npy')
    print("词表和嵌入矩阵已加载")
    return word2idx, embedding_matrix

def encode_sentence(tokens, word2idx):
    return [word2idx.get(token, 1) for token in tokens]

def clear_character(sentence):
    pattern1='[a-zA-Z0-9]'
    pattern2 = re.compile(u'[^\s1234567890:：' + '\u4e00-\u9fa5]+')
    pattern3='[’!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~]+'
    line1=re.sub(pattern1,'',sentence)   #去除英文字母和数字
    line2=re.sub(pattern2,'',line1)   #去除表情和其他字符
    line3=re.sub(pattern3,'',line2)   #去除去掉残留的冒号及其它符号
    new_sentence=''.join(line3.split()) #去除空白
    return new_sentence

def predict_sentiment(model, sentence, word2idx, device):
    sentence =clear_character(sentence)
    tokens = list(jieba.cut(sentence))
    indices = encode_sentence(tokens, word2idx)
    input_tensor = torch.tensor(indices).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(input_tensor)
        pred = torch.argmax(output, dim=1).item()
    label_map = {0: '消极', 1: '中性', 2: '积极'}
    return label_map[pred]
