import os
import math
from tqdm import tqdm
import json
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, help="model dir", required=True)
parser.add_argument('--dataset', type=str, help="dataset name", required=True)
parser.add_argument('--output', type=str, default=None)
args = parser.parse_args()

# モデルを読み込む
tokenizer = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model).to("cuda").eval()

# データセットのファイルを読み込む
for filename in os.listdir(args.dataset):
    all_data = []
    with open(os.path.join(args.dataset, filename)) as f:
        all_data += json.load(f)

# データセットを評価してスコアを計算する
scores = []
all_tokens = 0
for data in tqdm(all_data):
    # データセットのデータからプロンプトを作成する
    flow = [{"role": "system", "content": "人間として振る舞い、自然な対話を行いなさい"}]
    for i,d in enumerate(data["utterances"]):
        role = "user" if i%2 == 0 else "assistant"
        flow.append({"role": role, "content": d["utterance"]})

    # 1ターン毎にトークン化して、モデル出力部分のみのマスクも作る
    loss_mask, target_tokens = [], []
    for i in range(1, len(flow), 1): # 対話のターン毎にトークン化して、質問と回答でmaskを分ける
        current = tokenizer.apply_chat_template(flow[:i+1], tokenize=True) # トークン
        append_num = len(current['input_ids']) - len(target_tokens) # ターンの長さ
        append_mask = 1 if flow[i]["role"] == "assistant" else 0 # ターンが質問か回答か
        loss_mask.extend([append_mask] * append_num) # maskに追加する
        target_tokens = current['input_ids'] # 現在の出来上がったトークン列

    # loss_maskが0の場所を-100にしたlabelを作る
    target_tokens = torch.tensor(target_tokens).long()
    loss_mask = torch.tensor(loss_mask).long()
    label_tokens = target_tokens * loss_mask + (loss_mask - 1) * 100
    # バッチ方向の次元を追加する
    target_tokens = target_tokens.unsqueeze(0).to(model.device)
    label_tokens = label_tokens.unsqueeze(0).to(model.device)

    # perplexityを計算する
    with torch.inference_mode(): # labelsを渡して損失を得る
        outputs = model(input_ids=target_tokens, labels=label_tokens)
        
    # perplexityはトークン単位での平均なので、トークン数の合算値を保存しておく
    num_tokens_in_step = loss_mask.sum().item()
    all_tokens += num_tokens_in_step  # データセット内の評価対象トークン数
    scores.append(outputs.loss.item() * num_tokens_in_step)  # このステップの損失の合計を保存

# 全損失の合計を全トークン数で割り、1トークンあたりの平均損失を出す
perplexity = math.exp(sum(scores) / all_tokens)  # トークン単位での損失の対数
print(f"Perplexity: {perplexity:.4f}")
# 結果をファイルに保存する
if args.output:
    with open(args.output, "w") as wf:
        wf.write(f"{perplexity}")