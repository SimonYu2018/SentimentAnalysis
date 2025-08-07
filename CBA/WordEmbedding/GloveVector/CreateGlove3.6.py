from glove import Glove
from glove import Corpus
import pandas as pd
import ast


df = pd.read_csv('../vec_data.csv', encoding='utf-8')

df['comment_processed'] = df['comment_processed'].apply(ast.literal_eval)
#合并到一个列表
sentences = [sentence for sentence in df['comment_processed']]


# 生成共现矩阵
corpus = Corpus()
corpus.fit(sentences, window=10) # 生成共现矩阵的窗口大小为5
# 查看词汇表大小
print("词汇表大小:",{len(corpus.dictionary)})
# 查看共现矩阵
print(corpus.matrix)
# 创建 GloVe 模型实例
# no_components：向量维度，learning_rate：神经网络的学习率
glove = Glove(no_components=100, learning_rate=0.05)
# 训练 GloVe 模型
# corpus.matrix：共现矩阵，epochs：训练轮数，no_threads：线程数，verbose：是否显示训练进度
glove.fit(corpus.matrix, epochs=50, no_threads=4, verbose=True)
# 将词典添加到 GloVe 模型中，使单词与向量对应
glove.add_dictionary(corpus.dictionary)

glove.save('glove.bert-base-chinese')
print('训练结束')

# 保存为文本格式，供 gensim / 3.8 环境使用
with open('my_glove_vectors.txt', 'w', encoding='utf-8') as f:
    for word, idx in glove.dictionary.items():
        vec = glove.word_vectors[idx]
        f.write(f"{word} {' '.join(map(str, vec))}\n")
