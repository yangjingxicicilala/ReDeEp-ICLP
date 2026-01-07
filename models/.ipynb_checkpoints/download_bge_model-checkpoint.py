from transformers import AutoModel, AutoTokenizer
import os

# 创建模型保存目录
model_dir = "./bge-base-en-v1.5"
os.makedirs(model_dir, exist_ok=True)

model_name = "BAAI/bge-base-en-v1.5"

print("正在从镜像源下载模型...")
# 使用镜像源下载模型
model = AutoModel.from_pretrained(
    model_name,
    mirror="https://hf-mirror.com"
)

print("正在从镜像源下载分词器...")
# 使用镜像源下载分词器
tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    mirror="https://hf-mirror.com"
)

print("正在保存模型...")
# 保存模型
model.save_pretrained(model_dir)
print("正在保存分词器...")
# 保存分词器
tokenizer.save_pretrained(model_dir)

print(f"模型已成功下载并保存到 {model_dir}")