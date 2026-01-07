from datasets import load_from_disk
import json

# Load the Dolly dataset
dataset = load_from_disk('dataset/dolly-15k-data')

# Create source_info_dolly.jsonl
with open('dataset/source_info_dolly.jsonl', 'w', encoding='utf-8') as source_file:
    for i, example in enumerate(dataset['train']):
        # Create source info entry
        source_entry = {
            "source_id": str(i),
            "task_type": example['category'].replace('_', ' ').title(),
            "source": "Dolly-15k",
            "source_info": example['context'] if example['context'] else example['instruction'],
            "prompt": f"{example['instruction']}\n{example['context']}" if example['context'] else example['instruction']
        }
        source_file.write(json.dumps(source_entry, ensure_ascii=False) + '\n')

# Create response_dolly.jsonl
with open('dataset/response_dolly.jsonl', 'w', encoding='utf-8') as response_file:
    for i, example in enumerate(dataset['train']):
        # Create response entry
        response_entry = {
            "id": str(i),
            "source_id": str(i),
            "model": "dolly",
            "temperature": 0.7,
            "labels": [],
            "split": "train",
            "quality": "good",
            "response": example['response']
        }
        response_file.write(json.dumps(response_entry, ensure_ascii=False) + '\n')

print(f"Created source_info_dolly.jsonl and response_dolly.jsonl with {len(dataset['train'])} entries each.")
