import pandas as pd
import json
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score
from scipy.stats import pearsonr
from sklearn.preprocessing import MinMaxScaler
import argparse

parser = argparse.ArgumentParser(description='Script for processing data and models.')
parser.add_argument('--model_name', type=str, required=True, help='llama2-7b or llama2-13b or llama3.2-1b')
parser.add_argument('--dataset', type=str, default="ragtruth", help='ragtruth, dolly')
args = parser.parse_args()

def construct_dataframe(file_path, number):
    with open(file_path, "r") as f:
        response = json.load(f)

    data_dict = {
        "identifier": [],
        **{f"external_similarity_{k}": [] for k in range(number)},
        **{f"hyperbolic_score_{k}": [] for k in range(number)},
        **{f"parameter_knowledge_difference_{k}": [] for k in range(number)},
        "hallucination_label": []
    }

    for i, resp in enumerate(response):
        if resp.get("split") != "test":
            continue
        ext = resp["external_similarity"]
        hyp = resp["hyperbolic_score"]   # 与 external_similarity 结构一致
        pkd = resp["parameter_knowledge_difference"]
        lab = resp["hallucination_label"]
        # 对每个条目 j 展开
        for j in range(len(ext)):
            data_dict["identifier"].append(f"response_{i}_item_{j}")
            for k in range(number):
                data_dict[f"external_similarity_{k}"].append(ext[j][k])
                data_dict[f"hyperbolic_score_{k}"].append(hyp[j][k])
                data_dict[f"parameter_knowledge_difference_{k}"].append(pkd[j][k])
            data_dict["hallucination_label"].append(lab[j])

    df = pd.DataFrame(data_dict)
    return df

def linear_regression(df):
    features = df.drop(columns=["identifier", "hallucination_label"])
    labels = df["hallucination_label"]
    X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42)
    model = LogisticRegression(max_iter=10000)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    _ = accuracy_score(y_test, y_pred)
    _ = classification_report(y_test, y_pred)

def calculate_auc_pcc(df, number):
    # 为三类特征分别计算 AUC（以及可选 Pearson）
    auc_external_similarity = []
    auc_hyperbolic_score = []
    auc_parameter_knowledge_difference = []

    for k in range(number):
        # external/hyperbolic 越大越“不幻觉”，因此用 1 - label 做正类
        auc_ext = roc_auc_score(1 - df['hallucination_label'], df[f'external_similarity_{k}'])
        auc_external_similarity.append((auc_ext, f'external_similarity_{k}'))

        auc_hyp = roc_auc_score(1 - df['hallucination_label'], df[f'hyperbolic_score_{k}'])
        auc_hyperbolic_score.append((auc_hyp, f'hyperbolic_score_{k}'))

        # parameter_knowledge_difference 越大越“幻觉”，直接用 label 做正类
        auc_param = roc_auc_score(df['hallucination_label'], df[f'parameter_knowledge_difference_{k}'])
        auc_parameter_knowledge_difference.append((auc_param, f'parameter_knowledge_difference_{k}'))

    return auc_external_similarity, auc_parameter_knowledge_difference, auc_hyperbolic_score

def calculate_auc_pcc_32_32(
    df, top_n, top_k, alpha,
    auc_external_similarity, auc_parameter_knowledge_difference, auc_hyperbolic_score,
    m=1, beta=None
):
    """
    融合策略：
      - 取 external 的 top_n，hyperbolic 的 top_n，pkd 的 top_k
      - 分别求和得到三条信号：ext_sum, hyp_sum, pkd_sum
      - 逐条做 MinMax 归一化得到 ext_norm, hyp_norm, pkd_norm
      - 正向信号 = alpha * ext_norm + beta * hyp_norm （默认 beta = alpha）
      - difference = m * pkd_norm - 正向信号
      - 基于 item 与基于 response_group 的 AUC
    """
    if beta is None:
        beta = alpha

    collect_info = {}

    # 选外部相似度 top_n
    top_auc_external_similarity = sorted(auc_external_similarity, reverse=True)[:top_n]
    # 选超曲相似度 top_n
    top_auc_hyperbolic_score = sorted(auc_hyperbolic_score, reverse=True)[:top_n]

    # 记录选中的头部（保持你原来的记录逻辑）
    collect_info.update({
        "select_heads_external": [sorted_copy_heads[eval(name.split('_')[-1])] for _, name in top_auc_external_similarity],
        "select_heads_hyperbolic": [sorted_copy_heads[eval(name.split('_')[-1])] for _, name in top_auc_hyperbolic_score],
    })

    # 选 PKD 的 top_k
    top_auc_parameter_knowledge_difference = sorted(auc_parameter_knowledge_difference, reverse=True)[:top_k]
    if args.model_name == "llama2-13b":
        base_layer = 7
    else:
        base_layer = 0
    collect_info.update({"select_layers": [eval(name.split('_')[-1]) + base_layer for _, name in top_auc_parameter_knowledge_difference]})

    # 求和
    df['external_similarity_sum'] = df[[col for _, col in top_auc_external_similarity]].sum(axis=1)
    df['hyperbolic_score_sum'] = df[[col for _, col in top_auc_hyperbolic_score]].sum(axis=1)
    df['parameter_knowledge_difference_sum'] = df[[col for _, col in top_auc_parameter_knowledge_difference]].sum(axis=1)

    # 归一化
    scaler = MinMaxScaler()
    df['external_similarity_sum_normalized'] = scaler.fit_transform(df[['external_similarity_sum']])
    head_max, head_min = scaler.data_max_[0], scaler.data_min_[0]

    df['hyperbolic_score_sum_normalized'] = scaler.fit_transform(df[['hyperbolic_score_sum']])
    hyp_max, hyp_min = scaler.data_max_[0], scaler.data_min_[0]

    df['parameter_knowledge_difference_sum_normalized'] = scaler.fit_transform(df[['parameter_knowledge_difference_sum']])
    pkd_max, pkd_min = scaler.data_max_[0], scaler.data_min_[0]

    collect_info.update({
        "head_max_min": [head_max, head_min],
        "hyperbolic_max_min": [hyp_max, hyp_min],
        "layers_max_min": [pkd_max, pkd_min],
    })

    # 正向信号（ext + hyperbolic）
    df['positive_signal'] = alpha * df['external_similarity_sum_normalized'] + beta * df['hyperbolic_score_sum_normalized']

    # 融合差值：负向（pkd） - 正向（ext+hyp）
    df['difference_normalized'] = m * df['parameter_knowledge_difference_sum_normalized'] - df['positive_signal']

    # AUC（逐 item）
    auc_difference_normalized = roc_auc_score(df['hallucination_label'], df['difference_normalized'])
    person_difference_normalized, _ = pearsonr(df['hallucination_label'], df['difference_normalized'])

    # 按 response 分组取均值后再评估
    df['response_group'] = df['identifier'].str.extract(r'(response_\d+)')
    grouped_df = df.groupby('response_group').agg(
        difference_normalized_mean=('difference_normalized', 'mean'),
        hallucination_label=('hallucination_label', 'max')
    ).reset_index()

    min_val = grouped_df['difference_normalized_mean'].min()
    max_val = grouped_df['difference_normalized_mean'].max()
    collect_info.update({'final_max_min': [max_val, min_val]})
    grouped_df['difference_normalized_mean_norm'] = (grouped_df['difference_normalized_mean'] - min_val) / (max_val - min_val + 1e-12)

    auc_group = roc_auc_score(grouped_df['hallucination_label'], grouped_df['difference_normalized_mean_norm'])
    pcc_group, _ = pearsonr(grouped_df['hallucination_label'], grouped_df['difference_normalized_mean_norm'])

    return auc_group, pcc_group

if __name__ == "__main__":
    if args.model_name == "llama2-7b":
        topk_head_path = "./log/test_llama2_7B/topk_heads.json"
    elif args.model_name == "llama2-13b":
        topk_head_path = "./log/test_llama2_13B/topk_heads.json"
    elif args.model_name == "llama3-8b":
        topk_head_path =  "./log/test_llama3_8B/topk_heads.json"
    elif args.model_name == "llama3.2-1b":
        topk_head_path = "./ReDeEP/log/test_llama3.2_1B/topk_heads.json"
    else:
        print("model name error")
        exit(-1)

    with open(topk_head_path,'r') as f:
        copy_heads = json.load(f)
    sorted_copy_heads = sorted(copy_heads, key=lambda x: (x[0], x[1]))

    if args.model_name == "llama2-7b":
        if args.dataset == "ragtruth":
            data_path = "./log/test_llama2_7B/llama2_7B_response_v1.json"
        elif args.dataset == "dolly":
            data_path = "./log/test_llama2_7B/llama2_7B_response_v1_dolly.json"
        number = 32
    elif args.model_name == "llama2-13b":
        if args.dataset == "ragtruth":
            data_path = "./log/test_llama2_13B/llama2_13B_response_v1.json"
        elif args.dataset == "dolly":
            data_path = "./log/test_llama2_13B/llama2_13B_response_v1_dolly.json"
        number = 32
    elif args.model_name == "llama3-8b":
        if args.dataset == "ragtruth":
            data_path = "./log/test_llama3_8B/llama3_8B_response_v1.json"
        elif args.dataset == "dolly":
            data_path = "./log/test_llama2_13B/llama3_8B_response_v1_dolly.json"
        number = 32
    elif args.model_name == "llama3.2-1b":
        if args.dataset == "ragtruth":
            data_path = "./ReDeEP/log/test_llama3.2_1B/llama3.2_1B_response.json"
        elif args.dataset == "dolly":
            data_path = "./ReDeEP/log/test_llama3.2_1B/llama3.2_1B_response_dolly.json"
        number = 16
    else:
        print("model name error")
        exit(-1)

    df = construct_dataframe(data_path, number)
    auc_external_similarity, auc_parameter_knowledge_difference, auc_hyperbolic_score = calculate_auc_pcc(df, number)

    if args.model_name == "llama2-7b":
        if args.dataset == "ragtruth":
            i, j, k, m = 1, 10, 0.2, 1
        elif args.dataset == "dolly":
            i, j , k, m = 4, 3, 0.2, 1
    elif args.model_name == "llama2-13b":
        if args.dataset == "ragtruth":
            i, j, k, m = 2, 17, 0.6, 1
        elif args.dataset == "dolly":
            i, j, k, m = 4, 5, 0.6, 1
    elif args.model_name == "llama3-8b":
        if args.dataset == "ragtruth":
            i, j, k, m = 3, 30, 0.4, 1
        elif args.dataset == "dolly":
            i, j, k, m = 1, 1, 0.1, 1
    elif args.model_name == "llama3.2-1b":
        if args.dataset == "ragtruth":
            i, j, k, m = 1, 6, 0.8, 1
        elif args.dataset == "dolly":
            i, j , k, m = 4, 3, 0.2, 1
    else:
        print("model name error")
        exit(-1)

    # beta 默认等于 alpha(k)
    auc_difference_normalized, person_difference_normalized = calculate_auc_pcc_32_32(
        df, i, j, k, auc_external_similarity, auc_parameter_knowledge_difference, auc_hyperbolic_score, m=m, beta=0.6
    )

    if args.model_name == "llama2-7b":
        save_path = "./log/test_llama2_7B/ReDeEP(token).json"
    elif args.model_name == "llama2-13b":
        save_path = "./log/test_llama2_13B/ReDeEP(token).json"
    elif args.model_name == "llama3-8b":
        save_path = "./log/test_llama3_8B/ReDeEP(token).json"
    elif args.model_name == "llama3.2-1b":
        save_path = "./ReDeEP/log/test_llama3.2_1B/ReDeEP(token)_HSS.json"
    else:
        print("model name error")
        exit(-1)

    result_dict = {"auc": auc_difference_normalized, "pcc": person_difference_normalized}
    print(result_dict)
    with open(save_path, 'w') as f:
        json.dump(result_dict, f, ensure_ascii=False)
