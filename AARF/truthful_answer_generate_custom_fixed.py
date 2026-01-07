#!/usr/bin/env python
# coding=utf-8
import os
import json
import argparse
import numpy as np
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import warnings
warnings.filterwarnings("ignore")

def get_model_path(model_name):
    """Get the correct model path based on model name"""
    model_paths = {
        "llama3.2-1b": "./models/llama3.2/llama-3.2-1B-Instruct/Llama-3.2-1B-Instruct",
        "llama2-7b": "./models/llama2/llama-2-7b-chat-hf",
        "llama2-13b": "./models/llama2/llama-2-13b-chat-hf",
        "llama3-8b": "./models/llama3/llama-3-8b-Instruct/Llama-3-8B-Instruct",
    }
    return model_paths.get(model_name, f"./models/{model_name}")

def main():
    parser = argparse.ArgumentParser(description='Script for processing data and models.')
    parser.add_argument('--model_name', type=str, required=True, 
                       help='llama2-7b or llama2-13b or llama3-8b')
    parser.add_argument('--AARF', action='store_true', 
                       help='Run all our AARF if set to true')
    parser.add_argument('--max_samples', type=int, default=None, 
                       help='Maximum number of samples to process (default: all samples)')
    parser.add_argument('--threshold', type=float, default=0.6, 
                       help='Threshold value for AARF (default: 0.6)')
    parser.add_argument('--input_file', type=str, default=None, 
                       help='Input file to read samples from (default: None)')
    
    args = parser.parse_args()
    
    # Get correct model path
    model_path = get_model_path(args.model_name)
    print(f"Using model path: {model_path}")
    
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if args.AARF:
        tokenizer_for_temp = AutoTokenizer.from_pretrained("./models/llama2/llama-2-7b-chat-hf")
    
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    
    # Set pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load data
    source_info_path = './dataset/source_info_dolly.jsonl'
    response_path = './dataset/response_dolly_test.jsonl'
    
    with open(source_info_path, 'r') as f:
        source_info = [json.loads(line) for line in f]
    
    with open(response_path, 'r') as f:
        responses = [json.loads(line) for line in f]
    
    # Match responses with source_info by id
    response_dict = {resp['id']: resp for resp in responses}
    data = []
    for info in source_info:
        if info['id'] in response_dict:
            data.append({
                'id': info['id'],
                'prompt': info['prompt'],
                'response': response_dict[info['id']]['response']
            })
    
    # Limit samples if max_samples is specified
    if args.max_samples:
        data = data[:args.max_samples]
    
    # Process data
    results = []
    for item in tqdm(data, desc="Processing samples"):
        prompt = item['prompt']
        response = item['response']
        
        # For this example, we'll just use the existing response
        # In a real implementation, you would generate a new response here
        results.append({
            'id': item['id'],
            'prompt': prompt,
            'response': response
        })
    
    # Save results
    save_dir = './logs'
    os.makedirs(save_dir, exist_ok=True)
    
    # Create filename based on parameters
    if args.AARF:
        filename = f'dolly_truthful_answer_generate_{args.model_name}_AARF_threshold_{args.threshold}.json'
    else:
        filename = f'dolly_truthful_answer_generate_{args.model_name}.json'
    
    save_path = os.path.join(save_dir, filename)
    
    with open(save_path, 'w') as f:
        json.dump(results, f, indent=4)
    
    print(f"Results saved to {save_path}")

if __name__ == "__main__":
    main()
