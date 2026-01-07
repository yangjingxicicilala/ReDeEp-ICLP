import json

# 分析dolly数据集中的数据长度
def analyze_dolly_data():
    response_path = "dataset/response_dolly.jsonl"
    source_info_path = "dataset/source_info_dolly.jsonl"
    
    # 统计响应长度
    response_lengths = []
    response_data = []
    
    with open(response_path, 'r') as f:
        for i, line in enumerate(f):
            if i >= 100:  # 只分析前100条数据以节省时间
                break
            data = json.loads(line)
            response_lengths.append(len(data['response']))
            response_data.append(data)
    
    # 统计提示长度
    prompt_lengths = []
    source_data = []
    
    with open(source_info_path, 'r') as f:
        for i, line in enumerate(f):
            if i >= 100:  # 只分析前100条数据以节省时间
                break
            data = json.loads(line)
            prompt_lengths.append(len(data['prompt']))
            source_data.append(data)
    
    # 输出统计信息
    print(f"响应数据总数: {len(response_lengths)}")
    print(f"响应平均长度: {sum(response_lengths)/len(response_lengths):.2f}")
    print(f"响应最大长度: {max(response_lengths)}")
    print(f"响应最小长度: {min(response_lengths)}")
    
    print(f"\n提示数据总数: {len(prompt_lengths)}")
    print(f"提示平均长度: {sum(prompt_lengths)/len(prompt_lengths):.2f}")
    print(f"提示最大长度: {max(prompt_lengths)}")
    print(f"提示最小长度: {min(prompt_lengths)}")
    
    # 显示前10条数据作为示例
    print("\n前10条数据示例:")
    for i in range(min(10, len(response_data))):
        print(f"ID: {response_data[i]['id']}")
        print(f"响应: {response_data[i]['response'][:100]}{'...' if len(response_data[i]['response']) > 100 else ''}")
        print(f"响应长度: {len(response_data[i]['response'])}")
        print(f"提示: {source_data[i]['prompt'][:100]}{'...' if len(source_data[i]['prompt']) > 100 else ''}")
        print(f"提示长度: {len(source_data[i]['prompt'])}")
        print("-" * 50)
    
    # 过滤过长的数据（例如超过5000字符的）
    filtered_count = 0
    for i in range(len(response_data)):
        if len(response_data[i]['response']) + len(source_data[i]['prompt']) > 5000:
            filtered_count += 1
    
    print(f"\n过滤掉的过长数据数量 (响应+提示>5000字符): {filtered_count}")

if __name__ == "__main__":
    analyze_dolly_data()
