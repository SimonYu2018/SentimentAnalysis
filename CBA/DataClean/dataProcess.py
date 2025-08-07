from contextlib import nullcontext

import jieba
import jieba.analyse
import pandas as pd
import re

from tqdm import tqdm

#数据处理
def clear_character(sentence):
    pattern1='[a-zA-Z0-9]'
    pattern2 = re.compile(u'[^\s1234567890:：' + '\u4e00-\u9fa5]+')
    pattern3='[’!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~]+'
    line1=re.sub(pattern1,'',sentence)   #去除英文字母和数字
    line2=re.sub(pattern2,'',line1)   #去除表情和其他字符
    line3=re.sub(pattern3,'',line2)   #去除去掉残留的冒号及其它符号
    new_sentence=''.join(line3.split()) #去除空白
    return new_sentence

#分词处理，并用jieba对原始文本做分词,并去除停用词
def comment_cut(comment, stopwords_table):
    # TODO: 使用结巴完成对每一个comment的分词
    seg = list(jieba.cut(comment.strip()))
    seg = [i for i in seg if not i in stopwords_table]
    return seg

#情感标签原始
def annotation_label(comment):
    #负面标签
    if comment <3:
        return 0
    #正面标签
    elif comment >3:
        return 2
    #中立标签
    else:
        return 1
#文件路径
data_path ='comment_data.csv'
cleaned_data_path ='cleaned_data.csv'

data = pd.read_csv(data_path,encoding="utf-8'")
#数据条数
print("初始数据形状",data.shape)
#删除无用列
data = data.drop(columns =['commentorId','userNickName'],axis = 1)
#按评论进行去重，对于重复项，保留第一次出现的值
data = data.drop_duplicates(subset='comment',keep='first')
#去重后打印数据条数
print("去重之后的数据形状",data.shape)
#会将标签重新从零开始顺序排序,使用参数设置drop=True删除旧的索引序列
data = data.reset_index(drop=True)

#在["评论"]这一列使用定义的"clear_character"函数
data["comment_processed"]=data['comment'].apply(clear_character)

#分词处理
# 设置自定义教育表
jieba.load_userdict("div_dic.txt")
# 设置停用词表，暂时无作用，他主要是提取关键字用的
# jieba.analyse.set_stop_words("hit_stopwords.txt")
# 输出进度条
tqdm.pandas(desc='正在处理数据')
#加载提用词
with open('hit_stopwords.txt','r',encoding='utf-8') as words:
    stopwords = [i.strip() for i in words]
#调试显示
# print(stopwords)
# print(len(stopwords))
data['comment_processed'] = data['comment_processed'].progress_apply(comment_cut,args=(stopwords,))
#删除分词之后长度小于等于3的数据行
data = data[[len(each)>3 for each in data['comment_processed']]]
#根据mark列处理标签
tqdm.pandas(desc='正在标注数据')
data['label'] = data['mark'].progress_apply(annotation_label)
#删除之后后打印数据条数
print("处理之后的数据形状",data.shape)

data.to_csv(cleaned_data_path,index=False,header=True,encoding="utf-8")

