import json

# 检查过滤后的数据量
def check_filtered_data(max_length=5000, max_samples=10):
    # 读取response_dolly_spans.jsonl文件
    response_path = "./dataset/response_dolly_spans.jsonl"
    source_info_path = "./dataset/source_info_dolly_spans.jsonl"
    
    # 读取source_info数据
    source_info_dict = {}
    with open(source_info_path, 'r') as f:
        for line in f:
            data = json.loads(line)
            source_info_dict[data['source_id']] = data
    
    # 统计过滤后的数据量
    total_count = 0
    filtered_count = 0
    length_filtered_count = 0
    sample_count = 0
    
    with open(response_path, 'r') as f:
        for line in f:
            total_count += 1
            data = json.loads(line)
            
            # 获取对应的source_info
            source_id = data['source_id']
            if source_id in source_info_dict:
                prompt = source_info_dict[source_id]['prompt']
                response_rag = data['response']
                
                # 检查长度过滤
                if len(prompt) + len(response_rag) <= max_length:
                    length_filtered_count += 1
                    # 检查样本数量限制
                    if sample_count < max_samples:
                        sample_count += 1
    
    print(f"总数据量: {total_count}")
    print(f"长度过滤后数据量 (max_length={max_length}): {length_filtered_count}")
    print(f"最终处理数据量 (max_samples={max_samples}): {sample_count}")
    
    return total_count, length_filtered_count, sample_count

if __name__ == "__main__":
    check_filtered_data()
