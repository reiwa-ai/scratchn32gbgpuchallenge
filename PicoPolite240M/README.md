# PicoPolite240M



詳細な説明が書かれた書籍 → Comming Soon



## 学習パイプライン



![pipeline](pipeline.png)



### 事前学習

以下のデータを、トークンウィンドウ＝2000、fp32精度で1epoch分学習させます。RoPE θは3200に設定します。

- Wikipedia EN/JA
- [c4-ja-cleaned](https://huggingface.co/datasets/ayousanz/c4-ja-cleaned)



### 中間学習

トークンウィンドウを6400に拡大し、bf16精度で以下のデータを1epoch分学習させます。RoPE θは10000に設定します。

- [mini-FLAN](https://huggingface.co/datasets/nampdn-ai/mini-FLAN)
- [jpflan-raw](https://huggingface.co/datasets/Ego/jpflan-raw)
- [OpenOrca](https://huggingface.co/datasets/Open-Orca/OpenOrca)
- [OpenOrca-train-ja](https://huggingface.co/datasets/shumpei2525/OpenOrca-train-ja)

事前学習と中間学習では、 [google gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it) からの内部ステータスを、[FitNets](https://arxiv.org/abs/1412.6550)の手法で利用します。



### コンテキスト拡張

[LongRoPE](https://github.com/microsoft/longrope)を使い、コンテキストウィンドウを51200まで拡張します。



### SFT学習

以下のデータセットを、Curriculum1：4epoch、Curriculum2：3epoch、Curriculum3：2epoch分学習させます。[Assistant Axis](https://arxiv.org/abs/2601.10387)の手法で抽出したアシスタントベクトルを、活性化エンジニアリングで使用します。

- [PoliteChatDataset](https://huggingface.co/datasets/Reiwa-AI/PoliteChatDataset)



### アライメント学習

以下の手法でアライメント学習を行います。

- DPO学習
- GSPO学習
- RLHF学習



### モデルマージ

SFT学習後のモデルと、アライメント学習後のLoRAアダプターをマージします。マージの割合はベイズ最適化で探索します。



## ライセンス

This model utilizes [google gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it) for its tokenizer and activation engineering. Therefore, the [Gemma license](https://ai.google.dev/gemma/terms) applies.



