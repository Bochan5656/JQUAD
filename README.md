# JQUAD

このリポジトリは、JSQuADデータセットを用いて東北大学の日本語BERTモデル（`cl-tohoku/bert-base-japanese-whole-word-masking`）を質問応答（QA）タスク向けにファインチューニングするためのスクリプト群を含んでいます。

## 環境構築

以下のコマンドで環境を構築し、必要なパッケージをインストールします。

```bash
conda create -n JSQUAD python=3.10
conda activate JSQUAD
pip install torch transformers datasets fugashi unidic-lite ipadic tensorboard
```

## 学習の実行

データの前処理（SQuADフォーマットへの変換）を行い、以下のコマンドを実行することでモデルの学習を開始します。
※使用するスクリプトは最新の `run_qa.py` ではなく、Slow Tokenizerに対応した旧仕様の `run_squad.py` を使用しています。

```bash
python run_squad.py \
    --model_type bert \
    --model_name_or_path cl-tohoku/bert-base-japanese-whole-word-masking \
    --do_train \
    --do_eval \
    --max_seq_length 384 \
    --per_gpu_train_batch_size 12 \
    --learning_rate 3e-5 \
    --num_train_epochs 10 \
    --train_file JSQuAD_train.json \
    --predict_file JSQuAD_validation.json \
    --output_dir tmp/JSQuAD_ \
    --overwrite_output_dir \
    --threads 4
```

## 推論の実行
学習済みのモデル（`tmp/JSQuAD_/checkpoint-52500` など）を利用してQAタスクの推論を行うには、`JSQuAD.py` を実行します。
```bash
python JSQuAD.py
```
