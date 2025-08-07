import time
import os
os.environ["translators_default_region"] = "CN"
import pandas as pd
from tqdm import tqdm
import translators as ts
from multiprocessing import Pool
# 选择API和中间语言
API = 'baidu'   # 可选 'google' 'bing' 'baidu' 'sogou' 'youdao' 'tencent' 'alibaba' 等
MID_LANG = 'en'  # 中间语言
SRC_LANG = 'zh'  # 原始中文
TGT_LANG = 'zh'  # 回译目标（中文）


def back_translate_one(row,max_retry=5, sleep_time=2):
    comment, label = row[0], row[1]
    for i in range(max_retry):
        try:
            # 中文->英文->中文
            en = ts.translate_text(comment, translator=API, from_language=SRC_LANG, to_language=MID_LANG)
            zh = ts.translate_text(en, translator=API, from_language=MID_LANG, to_language=TGT_LANG)
            return [zh, label]
        except Exception as e:
            if i < max_retry - 1:
                print(f"第{i+1}次回译失败，重试中... ({e})")
                time.sleep(sleep_time)
            else:
                print(f"第{max_retry}次回译失败，跳过，返回原文。错误: {e}")
                return [comment, label]

def imap_unordered_bar(func, args, n_processes: int = 8):
    p = Pool(n_processes, maxtasksperchild=100)
    res_list = []
    with Pool(n_processes, maxtasksperchild=100) as p:
        with tqdm(total=len(args)) as pbar:
            for i, res in enumerate(p.imap_unordered(func, args)):
                pbar.update()
                res_list.append(res)
    return res_list

def main():
    df = pd.read_csv('./DataSet1/data1_copy.csv', encoding='utf-8')
    label_counts = df['label'].value_counts()
    max_count = label_counts.max()
    augmented_data = []

    # 少数类增强
    for label, count in label_counts.items():
        samples = df[df['label'] == label]
        if count < max_count:
            num_to_augment = max_count - count
            rows = samples[['comment', 'label']].sample(num_to_augment, replace=True).values.tolist()
            print(f'开始回译增强类别{label}，共{num_to_augment}条')
            # 多进程加速
            aug_results = imap_unordered_bar(back_translate_one, rows, n_processes=8)
            for aug_comment, aug_label in aug_results:
                augmented_data.append({'courseId':0,'comment': aug_comment, 'label': aug_label})

    # 合并并打乱
    df_aug = pd.DataFrame(augmented_data)
    df_all = pd.concat([df, df_aug], ignore_index=True)
    df_all = df_all.sample(frac=1).reset_index(drop=True)
    df_all.to_csv('./DataSet1/data1_backtranslation_balanced.csv', index=False, encoding='utf-8')
    print("机器回译增强后数据集后保存")

if __name__ == '__main__':
    main()