import json
import numpy as np
import matplotlib.pyplot as plt

# === Step 1: 读取数据 ===
with open("./ReDeEP/log/test_llama2_7B/llama2_7B_response_chunk.json", "r") as f:
    data = json.load(f)

# === Step 2: 提取每一层的 parametric knowledge scores ===
layer_scores_h = {}
layer_scores_t = {}

for item in data:
    for s in item["scores"]:
        label = s["hallucination_label"]
        pk_scores = s["parameter_knowledge_scores"]
        for layer, value in pk_scores.items():
            if label == 1:
                layer_scores_h.setdefault(layer, []).append(value)
            else:
                layer_scores_t.setdefault(layer, []).append(value)

# === Step 3: 计算 ΔP^l = P_H - P_T ===
diffs = []
layers = sorted(layer_scores_t.keys(), key=lambda x: int(x.split("_")[-1]))

print("Layer | #H | #T | ΔP")
for layer in layers:
    h_vals = layer_scores_h.get(layer, [])
    t_vals = layer_scores_t.get(layer, [])
    mean_h = np.mean(h_vals) if h_vals else 0
    mean_t = np.mean(t_vals) if t_vals else 0
    diff = mean_h - mean_t
    diffs.append(diff)
    print(f"{layer:>7} | {len(h_vals):>2} | {len(t_vals):>2} | {diff:>7.3f}")

# === Step 4: 绘制 ===
plt.figure(figsize=(8,4))
plt.bar(range(len(diffs)), diffs)
avg = np.mean(diffs)
plt.axhline(avg, color='r', linestyle='--', label=f'Average: {avg:.2f}')
plt.xlabel("Layers")
plt.ylabel("Difference in Parametric Knowledge Scores")
plt.title("Difference in Parametric Knowledge Scores (Hallucination - Truth)")
plt.legend()
plt.tight_layout()
plt.show()
