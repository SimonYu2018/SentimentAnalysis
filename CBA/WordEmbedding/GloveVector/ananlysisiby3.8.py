from gensim.models import KeyedVectors


glove_file = 'my_glove_vectors.txt'
# 加载模型
model = KeyedVectors.load_word2vec_format(glove_file, binary=False, no_header=True)

# 测试
print(model['学习'])
print(model.most_similar('上课'))
print(model.most_similar('讲课'))
