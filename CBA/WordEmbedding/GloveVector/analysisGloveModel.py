from glove import Glove
from glove import Corpus


glove =Glove.load('glove.bert-base-chinese')
word2idx = glove.dictionary
# 现有词表长度
length = len(word2idx)
word2idx['<pad>'] = length
word2idx['<unk>'] = length + 1
print(word2idx)
print(word2idx.get('<pad>'))

# similar_words =glove.most_similar('上课',number=10)
# print(similar_words)
#
# print(glove.word_vectors[glove.dictionary['上课']])