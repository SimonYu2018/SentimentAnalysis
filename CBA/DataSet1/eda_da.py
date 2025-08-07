import pandas as pd
import random
import jieba
from tqdm import tqdm
import OpenHowNet

OpenHowNet.download()

df = pd.read_csv('data1_copy.csv')
label_counts = df['label'].value_counts()
max_count = label_counts.max()

hownet_dict = OpenHowNet.HowNetDict(init_sim=True)

# print(dir(hownet_dict))
def get_synonyms(word):
    # 返回的是同义词词语组成的列表
    syns = hownet_dict.get_nearest_words(word,language='zh',K=3,merge=True)
    # print(f'原词：{word} 返回值：{syns}')
    return [w for w in syns if w != word] if syns else []

def smart_synonym_replacement(words, n=1):
    new_words = words.copy()
    count = 0
    indices = list(range(len(new_words)))
    random.shuffle(indices)
    for idx in indices:
        word = new_words[idx]
        syns = get_synonyms(word)
        if syns:
            new_word = random.choice(syns)
            new_words[idx] = new_word
            count += 1
        if count >= n:
            break
    return new_words

def random_insertion(words, n=1):
    new_words = words.copy()
    for _ in range(n):
        idx = random.randint(0, len(new_words)-1)
        new_words.insert(idx, new_words[idx])
    return new_words

def random_swap(words, n=1):
    new_words = words.copy()
    for _ in range(n):
        idx1 = random.randint(0, len(new_words)-1)
        idx2 = random.randint(0, len(new_words)-1)
        new_words[idx1], new_words[idx2] = new_words[idx2], new_words[idx1]
    return new_words

def random_deletion(words, p=0.1):
    if len(words) == 1:
        return words
    new_words = [word for word in words if random.random() > p]
    if len(new_words) == 0:
        return [words[random.randint(0, len(words)-1)]]
    return new_words

def eda(sentence, alpha_sr=0.1, alpha_ri=0.1, alpha_rs=0.1, p_rd=0.1, num_aug=1):
    seg_words = list(jieba.cut(sentence))
    aug_sentences = []
    for _ in range(num_aug):
        op = random.choice(['sr', 'ri', 'rs', 'rd'])
        if op == 'sr':
            aug = smart_synonym_replacement(seg_words, max(1, int(alpha_sr*len(seg_words))))
        elif op == 'ri':
            aug = random_insertion(seg_words, max(1, int(alpha_ri*len(seg_words))))
        elif op == 'rs':
            aug = random_swap(seg_words, max(1, int(alpha_rs*len(seg_words))))
        elif op == 'rd':
            aug = random_deletion(seg_words, p_rd)
        aug_sentences.append(''.join(aug))  # 去除空格
    return aug_sentences

# 开始增强
augmented_data = []
for label, count in label_counts.items():
    samples = df[df['label'] == label]
    if count < max_count:
        num_to_augment = max_count - count
        for i in tqdm(range(num_to_augment), desc=f'增强类别{label}'):
            row = samples.sample(1).iloc[0]
            aug_text = eda(row['comment'], num_aug=1)[0]
            augmented_data.append({'courseId':0,'comment': aug_text, 'label': label})

# 合并与保存
df_aug = pd.DataFrame(augmented_data)
df_all = pd.concat([df, df_aug], ignore_index=True)
df_all = df_all.sample(frac=1).reset_index(drop=True)
df_all.to_csv('data1_eda_balanced.csv', index=False)
print("已用智能中文同义词增强少数类并保存为 data1_eda_balanced.csv")
