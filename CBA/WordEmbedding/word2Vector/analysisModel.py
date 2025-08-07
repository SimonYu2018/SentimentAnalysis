# 加载模型
from gensim.models import Word2Vec

model = Word2Vec.load("word2vec_cbow_200.bert-base-chinese")

# 获取一个词的向量
vector = model.wv['一起']
print(f"课程的向量：{vector}")
print(model.wv.index_to_key) # 词表中所有词
print(f'词表中的数据为{len(model.wv.index_to_key)}条')

# 找到与“一起”最相似的词
similar_words = model.wv.most_similar('一起', topn=10)
print(similar_words)
# 找到与“教学”最相似的词
similar_words = model.wv.most_similar('授课', topn=10)
print(similar_words)
print(f'维度{model.vector_size}')
