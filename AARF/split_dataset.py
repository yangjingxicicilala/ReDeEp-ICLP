import json
import random

# 设置随机种子以确保可重复性
random.seed(42)

# 输入文件路径
input_file = "../dataset/response_dolly.jsonl"
output_train_file = "../dataset/response_dolly_train.jsonl"
output_test_file = "../dataset/response_dolly_test.jsonl"

# 读取所有数据
data = []
with open(input_file, 'r') as f:
    for line in f:
        data.append(json.loads(line))

print(f"总数据量: {len(data)}")

# 打乱数据
random.shuffle(data)

# 划分数据集 (80% 训练集, 20% 测试集)
split_index = int(len(data) * 0.8)
train_data = data[:split_index]
test_data = data[split_index:]

print(f"训练集大小: {len(train_data)}")
print(f"测试集大小: {len(test_data)}")

# 更新标签并写入文件
with open(output_train_file, 'w') as f:
    for item in train_data:
        item["split"] = "train"
        f.write(json.dumps(item) + '\n')

with open(output_test_file, 'w') as f:
    for item in test_data:
        item["split"] = "test"
        f.write(json.dumps(item) + '\n')

print("数据集划分完成!")
