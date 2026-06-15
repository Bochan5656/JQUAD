# JQUAD

このリポジトリは、JSQuADデータセットを用いて東北大学の日本語BERTモデル（`cl-tohoku/bert-base-japanese-whole-word-masking`）を質問応答（QA）タスク向けにファインチューニングするためのスクリプト群を含んでいます。

## 環境構築

以下のコマンドで環境を構築し、必要なパッケージをインストールします。

```bash
conda create -n JSQUAD python=3.10
conda activate JSQUAD
pip install torch transformers datasets fugashi unidic-lite ipadic tensorboard
```

## 学習の実行（JSQuADデータ）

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

## 学習の実行（NER2QAデータ使用）

NER vs QA の精度比較用に、共通のデータ分割（NER2QA）を使用して学習・検証する場合：

### 1. データ変換（NER2QAフォルダで実行）

```bash
cd ../NER2QA
python convert_ner_to_squad.py
```

### 2. QA学習

NER2QAデータは `is_impossible: true` を含むSQuAD v2形式のため、`--version_2_with_negative` フラグが必要です。

```bash
python run_squad.py \
    --model_type bert \
    --model_name_or_path cl-tohoku/bert-base-japanese-v2 \
    --do_train \
    --do_eval \
    --version_2_with_negative \
    --max_seq_length 384 \
    --per_gpu_train_batch_size 8 \
    --learning_rate 3e-5 \
    --num_train_epochs 1 \
    --train_file dataset/squad_v2_train.json \
    --predict_file dataset/squad_v2_validation.json \
    --output_dir tmp/NERvsQA \
    --overwrite_output_dir \
    --threads 4
```

### 主要オプションの違い（JSQuAD vs NER2QA）

| オプション | JSQuAD | NER2QA |
|---|---|---|
| `--version_2_with_negative` | 不要 | **必須** |
| `--data_dir` | なし（カレントDir） | `../NER2QA` |
| `--train_file` | `JSQuAD_train.json` | `squad_v2_train.json` |
| `--predict_file` | `JSQuAD_validation.json` | `squad_v2_validation.json` |

## 推論の実行
学習済みのモデル（`tmp/JSQuAD_/checkpoint-52500` など）を利用してQAタスクの推論を行うには、`JSQuAD.py` を実行します。
```bash
python JSQuAD.py
```

## 評価の実行（カテゴリ別・NER2QA）

学習済みモデルを使用して、質問文（NERのカテゴリ相当）ごとの Precision, Recall, F1 値を計算するには `evaluate_per_category.py` を実行します。
このスクリプトは、指定されたモデル（checkpoint）と評価データを用いて推論から評価までを一気通貫で行います。

```bash
python evaluate_per_category.py \
    --eval_file ../NER2QA/squad_v2_validation.json \
    --model_dir tmp/NER2QA_/checkpoint-100
```

### evaluate_per_category.py のオプション

| オプション | 必須 | 説明 |
|---|---|---|
| `--eval_file` | Yes | 評価用データファイル（例: `../NER2QA/squad_v2_validation.json`） |
| `--model_dir` | Yes | 評価対象の学習済みモデル(checkpoint)のパス |

