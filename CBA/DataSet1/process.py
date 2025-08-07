import pandas as pd
from sklearn.model_selection import train_test_split

# 读取原始数据
data = pd.read_csv("data1_eda.csv")  # 替换为你的原始 CSV 路径

# 第一步：先划分出训练集（70%）和临时集（30%）
train_data, temp_data = train_test_split(data, test_size=0.3, random_state=42, shuffle=True)

# 第二步：将临时集再划分为验证集（20%）和测试集（10%）
# 在剩余的 30% 中，验证集是 2/3，测试集是 1/3（因为 0.2/0.3 = 2/3）
val_data, test_data = train_test_split(temp_data, test_size=1/3, random_state=42, shuffle=True)

# 保存结果
train_data.to_csv("train_data.csv", index=False)
val_data.to_csv("val_data.csv", index=False)
test_data.to_csv("test_data.csv", index=False)

print("数据已按 7:2:1 分割并保存为 train.csv、val.csv 和 test.csv")

# sample_data = data.sample(n=100,random_state=42)
#
# sample_data.to_csv("qttest_data.csv", index=False)