import json

# 创建response_dolly_spans.jsonl文件
def create_response_dolly_spans():
    with open('dataset/response_dolly.jsonl', 'r', encoding='utf-8') as input_file, \
         open('dataset/response_dolly_spans.jsonl', 'w', encoding='utf-8') as output_file:
        
        for line in input_file:
            data = json.loads(line)
            # 添加空的response_spans字段
            data['response_spans'] = []
            output_file.write(json.dumps(data, ensure_ascii=False) + '\n')
    
    print("Created response_dolly_spans.jsonl")

# 创建source_info_dolly_spans.jsonl文件
def create_source_info_dolly_spans():
    with open('dataset/source_info_dolly.jsonl', 'r', encoding='utf-8') as input_file, \
         open('dataset/source_info_dolly_spans.jsonl', 'w', encoding='utf-8') as output_file:
        
        for line in input_file:
            data = json.loads(line)
            # 添加空的prompt_spans字段
            data['prompt_spans'] = []
            output_file.write(json.dumps(data, ensure_ascii=False) + '\n')
    
    print("Created source_info_dolly_spans.jsonl")

if __name__ == "__main__":
    create_response_dolly_spans()
    create_source_info_dolly_spans()
