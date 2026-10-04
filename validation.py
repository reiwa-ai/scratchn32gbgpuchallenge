import os
import random
from tqdm import tqdm
from datasets import load_dataset
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, help="model dir", required=True)
parser.add_argument('--dataset', type=str, help="dataset name", required=True)
parser.add_argument('--temperature', type=float, default=0.3)
parser.add_argument('--max_new_tokens', type=int, default=512)
parser.add_argument('--num_try', type=int, default=5)
parser.add_argument('--output', type=str, default=None)
args = parser.parse_args()

# モデルを読み込む
tokenizer = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, device_map="auto").eval()
# Qwen3の場合は推論スキップのタグを付ける
no_think = " /no_think" if "Qwen3" in args.model else ""

def make_prompt(data):
    answers = tuple()
    # データセットのデータからプロンプトと正解を返す
    if args.dataset == "JCommonsenseQA":
        # 質問の選択肢を作る
        choice_list = [data[f"choice{i}"] for i in range(5)]
        # 複数回試行する際に選択肢の順序を変えて試す
        random.shuffle(choice_list)
        # 選択肢のテキストにする
        choices = " ".join([f"{i}.{c}" for i,c in zip(("A","B","C","D","E"), choice_list)])
        # 質問のプロンプトを作る
        prompt = data["question"] + "\nChoice: " + choices + no_think
        chatflow = [{"role": "user", "content": prompt}]
        # 正解を取り出す
        original = data["label"]
        answer = data[f"choice{original}"]
        index = choice_list.index(answer)  # シャッフルしてあるので今のインデックスを探す
        # 含まれたら正解となる文字列の候補を作る
        char = ("A","B","C","D","E")[index]
        for a in (char, answer, f"{char}.{answer}", f"{char}. {answer}"):
            answers += (f'は「{a}」で', f'{a}です', f'{a}でございます', f'答えは{a}', f'**{a}**')
    else:
        # 質問の選択肢を作る
        choice_list = [data["choices"]["text"][i] for i in range(5)]
        # 複数回試行する際に選択肢の順序を変えて試す
        random.shuffle(choice_list)
        # 選択肢のテキストにする
        choices = " ".join([f"{i}.{c}" for i,c in zip(("A","B","C","D","E"), choice_list)])
        # 質問のプロンプトを作る
        prompt = data["question"] + "\nChoice: " + choices + no_think
        chatflow = [{"role": "user", "content": prompt}]
        # 正解を取り出す
        original = list(data["choices"]["label"]).index(data["answerKey"])
        answer = list(data["choices"]["text"])[original]
        index = choice_list.index(answer)  # シャッフルしてあるので今のインデックスを探す
        # 含まれたら正解となる文字列の候補を作る
        char = ("A","B","C","D","E")[index]
        for a in (char, answer, f"{char}.answer", f"{char}. answer"):
            answers += (f'answer is {a}', f'answer is the {a}', f'answer is "{a}"', f'**{a}**')
    return chatflow, answers

# データセットを評価してスコアを計算する
dataset = load_dataset(args.dataset)
scores = []
for data in tqdm(dataset["validation"]):
    # N回生成して平均値を取る
    for _ in range(args.num_try):
        # プロンプトと正解を取得する
        chatflow, answers = make_prompt(data)

        # 回答を生成する
        prompt = tokenizer.apply_chat_template(chatflow, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            outputs = model.generate(**inputs, max_new_tokens=args.max_new_tokens,\
                                     do_sample=True, temperature=args.temperature)
        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        reply = tokenizer.decode(new_tokens, skip_special_tokens=True)
        # 「A. 回答」を「A.回答」にして、回答のみ返すパターン(<SOT>A.回答<EOT>)も正解にする

        # 正解のみ含まれているかチェックする
        success = sum([answer in reply for answer in answers]) > 0
        scores.append(1 if success else 0) # 正解か不正解かを保存

# 正解率でスコアを表示する
accuracy = (sum(scores) / len(scores)) * 100
print(f"正解率: {accuracy:.2f}%")
# 結果をファイルに保存する
if args.output:
    with open(args.output, "w") as wf:
        wf.write(f"{accuracy}")
