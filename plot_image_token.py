# Add overall mean line to bar chart of Δ hyperbolic_score (Hallucination - Truth)
import json, os
import numpy as np
import matplotlib.pyplot as plt

in_path = "./ReDeEP/log/test_llama3.2_1B/llama3.2_1B_response.json"
out_png = "hyperbolic_diff_layers_bar_tokensxlayers_meanline1.png"

with open(in_path, "r", encoding="utf-8") as f:
    data = json.load(f)

# Pool containers grow dynamically based on max L across items
pooled_truth, pooled_hallu = [], []

for item in data:
    hs_tl = item["external_similarity"]             # [tokens x layers]
    hl = item["hallucination_label"]             # [tokens]
    if not hs_tl or not isinstance(hs_tl[0], list):
        continue
    # Ensure rectangular (trim to shortest length across tokens)
    min_layers = min(len(row) for row in hs_tl)
    hs_tl = [row[:min_layers] for row in hs_tl]  # [tokens x layers]
    # Transpose to [layers x tokens]
    hs_lt = [list(col) for col in zip(*hs_tl)]   # [layers x tokens]
    L = len(hs_lt)
    # Ensure pooled capacity
    while len(pooled_truth) < L:
        pooled_truth.append([])
        pooled_hallu.append([])
    # Pool per layer (align tokens length with labels)
    n_tokens = min(len(hs_lt[0]), len(hl)) if L>0 else 0
    for li in range(L):
        layer_scores = hs_lt[li][:n_tokens]
        for s, y in zip(layer_scores, hl[:n_tokens]):
            (pooled_hallu if y==1 else pooled_truth)[li].append(s)

L = len(pooled_truth)
diffs = []
for li in range(L):
    hall, tru = pooled_hallu[li], pooled_truth[li]
    m_h = float(np.mean(hall)) if hall else float("nan")
    m_t = float(np.mean(tru)) if tru else float("nan")
    diffs.append(m_h - m_t)

# Compute overall mean (excluding NaNs)
diffs_array = np.array(diffs, dtype=np.float32)
mean_diff = np.nanmean(diffs_array)

# Bar chart + mean line
plt.figure(figsize=(9, 4.5))
xs = np.arange(L)
plt.bar(xs, diffs, edgecolor="black", color="skyblue", label="Δ per layer")
plt.axhline(mean_diff, color="red", linestyle="--", linewidth=2, label=f"Mean Δ = {mean_diff:.4f}")
plt.xlabel("Layers")
plt.ylabel("Δ hyperbolic_score (Hallucination - Truth)")
plt.title("Overall Difference in Hyperbolic Score by Layer (Hallucination - Truth)")
plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.legend()
plt.tight_layout()
# plt.savefig(out_png, dpi=200)
plt.show()