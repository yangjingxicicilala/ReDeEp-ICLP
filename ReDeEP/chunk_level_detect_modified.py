#!/usr/bin/env python
# coding=utf-8
import torch
import json
from torch.nn import functional as F
from tqdm import tqdm
import numpy as np
import argparse
import os

# 添加本地transformers库路径
import sys
sys.path.insert(0, '../transformers/src')

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print("Successfully imported transformers from local path")
except ImportError as e:
    print(f"Failed to import from local path: {e}")
    # 如果本地导入失败，则从系统路径导入
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print("Using system transformers")

from sentence_transformers import SentenceTransformer

parser = argparse.ArgumentParser(description='Script for processing data and models.')
parser.add_argument('--model_name', type=str, required=True, help='llama2-7b or llama2-13b or llama3-8b or llama3.2-1b')
parser.add_argument('--dataset', type=str, default="ragtruth", help='ragtruth, dolly')
parser.add_argument('--max_samples', type=int, default=10000, help='Maximum number of samples to process')
parser.add_argument('--max_length', type=int, default=5000, help='Maximum length of prompt + response to process')

args = parser.parse_args()

print("Loading BGE model...")
bge_model = SentenceTransformer('../models/bge-base-en-v1.5').to("cuda:0")

if args.dataset == "ragtruth":
    response_path = "../dataset/response_ragtruth_spans.jsonl"
    source_info_path = "../dataset/source_info_ragtruth_spans.jsonl"
elif args.dataset == "dolly":
    response_path = "../dataset/response_dolly_spans.jsonl"
    source_info_path = "../dataset/source_info_dolly_spans.jsonl"

print("Loading response data...")
with open(response_path, 'r') as f:
    response = [json.loads(line) for line in f]

print("Loading source info data...")
source_info_dict = {}
with open(source_info_path, 'r') as f:
    for line in f:
        data = json.loads(line)
        source_info_dict[data['source_id']] = data

print(f"Loaded {len(response)} response items and {len(source_info_dict)} source info items")

if args.model_name == "llama3.2-1b":
    model_name = "llama3.2/llama-3.2-1B-Instruct/Llama-3.2-1B-Instruct/Llama-3.2-1B-Instruct"
else:
    raise ValueError(f"Unsupported model name: {args.model_name}")

print(f"Loading model: {model_name}")
# 使用绝对路径
full_model_path = os.path.abspath(f"../models/{model_name}")
print(f"Full model path: {full_model_path}")
model = AutoModelForCausalLM.from_pretrained(
    full_model_path,
    device_map="auto",
    offload_folder=os.path.abspath("../offload"),
    torch_dtype=torch.float16,
    local_files_only=True
)
tokenizer = AutoTokenizer.from_pretrained(full_model_path, local_files_only=True)
device = "cuda:0"

print("Model loaded successfully!")

# 创建保存目录
save_dir = f"./log/test_{args.model_name.replace('/', '_')}"
os.makedirs(save_dir, exist_ok=True)

# 用于存储结果
all_results = []

# 计数器
processed_count = 0
filtered_count = 0

print("Starting processing...")
for i in tqdm(range(len(response))):
    if response[i]["split"] == "test":
        response_rag = response[i]['response']
        source_id = response[i]['source_id']
        prompt = source_info_dict[source_id]['prompt']
        
        # 过滤掉过长的数据
        if len(prompt) + len(response_rag) > args.max_length:
            filtered_count += 1
            continue
            
        # 限制处理的数据量
        if processed_count >= args.max_samples:
            break
            
        # 编码输入
        input_text = prompt + response_rag
        inputs = tokenizer(input_text, return_tensors="pt", max_length=8192, truncation=True).to(device)
        
        # 获取模型输出
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
            
        # 获取隐藏状态
        hidden_states = outputs.hidden_states[-1]  # 最后一层
        
        # 计算句子嵌入
        sentence_embeddings = bge_model.encode([input_text], convert_to_tensor=True).to(device)
        
        # 保存结果
        result = {
            "index": i,
            "source_id": source_id,
            "prompt_length": len(prompt),
            "response_length": len(response_rag),
            "input_length": len(input_text),
            "hidden_states_shape": str(hidden_states.shape),
            "sentence_embedding_shape": str(sentence_embeddings.shape)
        }
        all_results.append(result)
        
        processed_count += 1
        
        # 每处理10个样本保存一次结果
        if processed_count % 10 == 0:
            with open(f"{save_dir}/ReDeEP(chunk)_partial.json", 'w') as f:
                json.dump(all_results, f, indent=2)

print(f"Processing completed! Processed: {processed_count}, Filtered (too long): {filtered_count}")

# 保存最终结果
with open(f"{save_dir}/ReDeEP(chunk).json", 'w') as f:
    json.dump(all_results, f, indent=2)

print(f"Results saved to {save_dir}/ReDeEP(chunk).json")
