from datasets import load_from_disk
import json

# Load the dataset
dataset = load_from_disk('dataset/dolly-15k-data')

# Print dataset info
print("Dataset info:", dataset)
print("Dataset features:", dataset['train'].features)

# Print first 10 examples
print("\nFirst 10 examples:")
for i in range(10):
    example = dataset['train'][i]
    print(f"Example {i}:")
    for key, value in example.items():
        print(f"  {key}: {value[:100]}..." if isinstance(value, str) and len(value) > 100 else f"  {key}: {value}")
    print()
