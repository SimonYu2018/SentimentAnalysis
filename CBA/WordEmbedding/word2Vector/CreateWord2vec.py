import  pandas as pd
from gensim.models import Word2Vec
import ast



# 1. 读取 CSV 文件
df = pd.read_csv('../vec_data.csv', encoding='utf-8')

# # 2. 提取评论列
df['comment_processed'] = df['comment_processed'].apply(ast.literal_eval)
#合并到一个列表
sentences = [sentence for sentence in df['comment_processed']]
print(len(sentences ))

# vector_size: 词向量维度
# window: 窗口大小
# min_count:最低词频，过滤语料库中出现次数少于3次的词，可以减少噪声，提升模型效果。
# epochs: 训练轮数；
# negative: 负采样；
# sg: 0表示CBOW模型，1表示skip-gram模型
model = Word2Vec(sentences ,vector_size = 300, window = 5 , min_count = 1, epochs=100, negative=10 ,sg=0)
# 保存模型
model.save("word2vec_cbow_300.bert-base-chinese")
print('训练结束！')
