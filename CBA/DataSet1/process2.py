import jieba
import pandas as pd
import re
from tqdm import tqdm

# 数据清洗：去英文字母、数字、特殊符号、空白
def clear_character(sentence):
    pattern1 = '[a-zA-Z0-9]'
    pattern2 = re.compile(u'[^\s1234567890:：' + '\u4e00-\u9fa5]+')
    pattern3 = '[’!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~]+'
    line1 = re.sub(pattern1, '', str(sentence))   # 去除英文字母和数字
    line2 = re.sub(pattern2, '', line1)           # 去除表情和其他字符
    line3 = re.sub(pattern3, '', line2)           # 去除冒号及其它符号
    new_sentence = ''.join(line3.split())         # 去除空白
    return new_sentence

# 分词+去停用词
def comment_cut(comment, stopwords_table):
    seg = list(jieba.cut(comment.strip()))
    seg = [i for i in seg if i not in stopwords_table and len(i.strip()) > 0]
    return seg

# 文件路径
data_path = 'data1_backtranslation_balanced.csv'                # 原始数据路径
cleaned_data_path = 'data1_bt.csv'  # 输出路径

data = pd.read_csv(data_path, encoding="utf-8")
print("初始数据形状", data.shape)

# 按评论去重
data = data.drop_duplicates(subset='comment', keep='first')
print("去重之后的数据形状", data.shape)
data = data.reset_index(drop=True)

# 清洗文本
data["comment_processed"] = data['comment'].apply(clear_character)
# 设置自定义教育表
jieba.load_userdict("div_dic.txt")
# 加载停用词表
with open('hit_stopwords.txt','r',encoding='utf-8') as words:
    stopwords = set(i.strip() for i in words)

# 分词并去除停用词，显示进度条
tqdm.pandas(desc='分词进度')
data['comment_processed'] = data['comment_processed'].progress_apply(comment_cut, args=(stopwords,))

# 删除分词长度小于等于3或过长的数据行
data = data[data['comment_processed'].apply(lambda x: 3 < len(x) < 200)]

print("最终处理后数据形状", data.shape)

# 保存新数据集
data.to_csv(cleaned_data_path, index=False, header=True, encoding="utf-8")
print(f"处理完毕，已保存到 {cleaned_data_path}")
