# REDEEP 复现：基于机制可解释性的 RAG 幻觉检测与缓解

**ReDeEP: Detecting Hallucination in Retrieval-Augmented Generation via Mechanistic Interpretability（复现项目）**

项目是在**资源受限（1B 级模型）**条件下复现论文,论文核心结论如下：

* 幻觉来自**外部检索证据利用不足**与**参数知识过度注入**两类机制的混杂影响；
* 通过机制可解释性指标 **ECS（External Context Score）** 与 **PKS（Parametric Knowledge Score）** 对上述机制解耦；
* 基于解耦信号实现 **ReDeEP 检测（Token/Chunk）**，并实现无需训练的推理阶段干预 **AARF**。

---

## 1. 项目概览

### 1.1 复现内容

* ✅ 复现 **ECS**：基于注意力头对外部上下文的关注与语义一致性计算 token-level / response-level 外部证据利用程度
* ✅ 复现 **PKS**：基于 FFN 前后 hidden state 的 Logit Lens 分布差异（JSD）衡量参数知识注入程度
* ✅ 复现 **ReDeEP（TOKEN / CHUNK）**：将 ECS/PKS 作为协变量纳入回归/打分框架，输出幻觉风险分数
* ✅ 复现 **AARF（Add Attention Reduce FFN）**：生成时实时监控风险分数，动态放大 Copying Heads、抑制 Knowledge FFNs
* ✅ 数据集适配与预处理：RAGTruth、Dolly（格式转换为项目所需 JSONL 结构）
* ✅ 复现实验与指标：AUC、PCC，复现趋势与原论文一致（Chunk > Token）

### 1.2 复现模型选择（与原文对比）

| 项目    | 原文设置                      | 本复现设置                       |
| ----- | ------------------------- | --------------------------- |
| 主要模型  | Llama2-7B-Chat / 13B-Chat | **Llama3.2-1B（资源受限）**       |
| 干预评估器 | GPT-4o                    | **Qwen3（评估生成真实性）**          |
| 嵌入模型  | （原文配置）                    | **bge-base-en-v1.5（从魔塔获取）** |

---

## 2. 方法说明

### 2.1 幻觉机制（论文核心结论对齐）

* **Copying Heads**：中间层特定注意力头通过 OV 电路“复制”检索证据进入残差流；失效会导致外部证据丢失或未被利用
* **Knowledge FFNs**：深层 FFN 是参数知识主要存储/激活位置；在冲突情境下异常活跃，向残差流注入过多“内部记忆”，压制外部证据

### 2.2 两个机制指标

* **ECS（External Context Score）**：生成 token 的语义是否与其高注意力外部上下文 token 语义接近（余弦相似度，越高越好）
* **PKS（Parametric Knowledge Score）**：FFN 前后 Logit Lens 分布差异（JSD，越高说明参数知识注入越强）

### 2.3 ReDeEP 检测

* **Token-level**：对每个 token 汇总关键 FFN/Head 的 ECS/PKS 信号并回归/打分
* **Chunk-level**：对上下文/响应分块计算 ECS/PKS，稳定性更高、噪声更低、部署更友好

### 2.4 AARF 干预（无需训练）

生成每个 token 时：若风险分数超过阈值 τ，则

* 放大 Copying Heads 输出（增强外部证据利用）
* 抑制 Knowledge FFNs 输出（减少参数知识干扰）

---

## 3. 环境依赖与硬件

### 3.1 Python 版本

* Python `3.9.18`

### 3.2 主要依赖（与你报告一致）

建议直接使用 `requirements.txt` 或 `pip freeze` 导出版本；关键包示例：

* `torch==2.8.0`
* `transformers==4.42.0.dev0`（注意：本项目可能依赖**本地魔改 transformers**）
* `accelerate==0.23.0`
* `scikit-learn==1.6.1`
* `sentence-transformers==5.1.1`
* `numpy==2.0.2`, `scipy==1.13.1`, `pandas==2.3.3`

### 3.3 推荐硬件

* GPU：**vGPU-32GB**（建议 32G，否则开启 attentions/hidden_states 易 OOM）
* CPU：Xeon Platinum 8470Q（或同级别）

---

## 4. 快速开始（Quickstart）

### 4.1 创建环境与安装依赖

```bash
conda create -n redeep python=3.9.18 -y
conda activate redeep
pip install -r requirements.txt
```

### 4.2 （重要）确保使用本地魔改 transformers（如需要）

如果你的代码依赖自定义参数（例如 `disturb_head_ids`），请在脚本开头加入：

```python
import sys
sys.path.insert(0, "/path/to/your/local_transformers")
```

并确认运行时加载的是该路径下的 transformers，而非系统安装版本。

---

## 5. 数据准备

### 5.1 数据格式

项目期望数据包含两类 JSONL：

* `source_info_*.jsonl`：source_id、task_type、source、source_info、prompt …
* `response_*.jsonl`：id、source_id、model、response、split、quality、response_spans …

### 5.2 Dolly 数据集转换

将原始 Dolly-15K（HF datasets / Arrow）转换为项目格式，并执行：

* 长度过滤（例如 response token < 5 或 > 2048 的过滤）
* 字段完整性校验
* 去重
* 通过 `source_id` 对齐 `source_info` 与 `response`

示例：

```bash
python scripts/preprocess_dolly.py \
  --input_dolly_path /path/to/dolly \
  --output_source_jsonl dataset/source_info_dolly.jsonl \
  --output_response_jsonl dataset/response_dolly.jsonl \
  --max_tokens 2048
```

---

## 6. 运行复现流程

### 6.1 计算 ECS / PKS

> 注意：开启 `output_attentions=True` 和 `output_hidden_states=True` 会显著增加显存占用

```bash
python scripts/compute_ecs_pks.py \
  --model_path models/llama3.2-1b \
  --source_jsonl dataset/source_info_ragtruth.jsonl \
  --response_jsonl dataset/response_ragtruth.jsonl \
  --max_seq_len 4096 \
  --output_dir outputs/ecs_pks/ragtruth
```

对 Dolly 同理。

### 6.2 训练/评估 ReDeEP（Token / Chunk）

```bash
python scripts/train_redeep.py \
  --ecs_pks_dir outputs/ecs_pks/ragtruth \
  --granularity chunk \
  --output_dir outputs/redeep_scores/ragtruth_chunk
```

将 `--granularity token` 可切到 token-level。

### 6.3 运行 AARF 干预生成

```bash
python scripts/run_aarf_generate.py \
  --model_path models/llama3.2-1b \
  --inputs dataset/source_info_ragtruth.jsonl \
  --add_attention_weight 1.2 \
  --reduce_ffn_weight 0.8 \
  --tau 0.4 \
  --output_path outputs/aarf_generations/ragtruth_tau0.4.jsonl
```

### 6.4 用 Qwen3 做对比评估（baseline vs AARF）

```bash
python scripts/eval_with_qwen3_judge.py \
  --baseline outputs/aarf_generations/baseline.jsonl \
  --aarf outputs/aarf_generations/ragtruth_tau0.4.jsonl \
  --output outputs/aarf_generations/judge_results_tau0.4.jsonl
```

---

## 7. 复现实验结果

### 7.1 ReDeEP 幻觉检测性能（Llama3.2-1B）

评估指标：

* **AUC**：区分幻觉/非幻觉能力
* **PCC**：预测分数与真实标签相关性

| 数据集      | 粒度    | AUC（复现） | PCC（复现） |
| -------- | ----- | ------: | ------: |
| RAGTruth | Chunk |  0.6237 |  0.2196 |
| RAGTruth | Token |  0.5619 |  0.1055 |
| Dolly    | Chunk |  0.6328 |  0.2038 |
| Dolly    | Token |  0.6148 |  0.1978 |

**结论对齐原文趋势：Chunk-level 优于 Token-level**（更稳定、噪声更低、效率更好）。
绝对数值低于原文（7B/13B/8B）主要源自模型规模差异与评估样本规模限制。

### 7.2 AARF 干预效果（现象与分析）

* AARF 在 1B 模型上的效果对 **阈值 τ** 与超参较敏感
* 在部分样例中能减少明显幻觉（更贴近外部上下文），但也可能出现评估不稳定
* 本复现采用 `add_attention_weight=1.2`、`reduce_ffn_weight=0.8`，并测试 τ∈{0.6,0.4,0.2}

---

## 8. 复现难点与解决方案（Troubleshooting）

### 8.1 CUDA OOM（显存不足）

**原因**：输入过长（如 12000 tokens）+ 同时保存 attentions/hidden_states + 内存碎片
**解决**：

* 使用 **32G GPU**
* 限制 `max_seq_len=4096`，跳过超长样本
* 每个样本后 `torch.cuda.empty_cache()` + `gc.collect()`
* 中间变量及时 `del`，或迁移到 CPU

### 8.2 模型与输入设备不匹配（CPU/GPU）

使用 `device_map="auto"` 时，输入不会自动搬运到模型设备：

```python
input_ids = input_ids.to(model.device)
prefix_ids = prefix_ids.to(model.device)
```

### 8.3 缺少 Llama3.2-1B 层范围配置

如果出现 `"Invalid model name when setting layer range!"`：
为 llama3.2-1b 补充 `start_layer` 与 `number_of_layers` 配置。

### 8.4 `topk_heads.json` 格式不匹配

代码期望 list，但文件是 dict 会触发：
`list indices must be integers or slices, not str`
解决：改成纯列表，例如：

```json
[[0,0],[1,1],[2,2]]
```

### 8.5 未使用本地 transformers（缺少自定义参数）

确保脚本 `sys.path.insert(0, "/path/to/local_transformers")` 在最前。

---


