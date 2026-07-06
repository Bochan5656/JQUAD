# JQUAD

このリポジトリは、JSQuADデータセットを用いて東北大学の日本語BERTモデル（`cl-tohoku/bert-base-japanese-whole-word-masking`）を質問応答（QA）タスク向けにファインチューニングするためのスクリプト群を含んでいます。

## 環境構築

以下のコマンドで環境を構築し、必要なパッケージをインストールします。

```bash
conda create -n JSQUAD python=3.10
conda activate JSQUAD
pip install torch transformers datasets fugashi unidic-lite ipadic tensorboard
```

---

## フォルダ構成

SQuAD形式のスパン抽出QAとして固有表現を回答させるアプローチの学習・評価コード一式。

| サブフォルダ | 内容 |
|---|---|
| `code/` | 学習スクリプト（`run_squad.py`）、評価（`eval_model.py`）、デモ（`demo.py`）、データセット処理（`dataset.py`）など |
| `dataset/` | JSQuADデータ（`JSQuAD_train.json` 等）およびNER2QA変換済みデータ（`squad_v2_*.json`）、BERTキャッシュ |
| `lib/` | Transformersライブラリ（Slow Tokenizer対応の旧バージョン） |
| `docs/` | QA固有の実装メモ |
| `logs/` | 評価出力、W&Bログ |
| `model/` | 学習済みチェックポイント |

---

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

NER vs QA の精度比較用に、共通のデータ分割（create_dataset）を使用して学習・検証する場合：

## 同条件比較の共有設定

NER と QA を公平に比較するため、両アプローチで以下のハイパーパラメータを統一しています。

| 項目 | 値 |
|---|---|
| ベースモデル | `cl-tohoku/bert-base-japanese-v2` |
| エポック数 (epochs) | 2 |
| バッチサイズ (batch size) | 8 |
| 学習率 (learning_rate) | 3e-5 |
| ウォームアップ (warmup_steps) | 500 |
| 重み減衰 (weight_decay) | 0.01 |
| 乱数シード (seed) | 42 |
| 最大系列長 (max_seq_length) | 384 |
| データ分割 | 同一Wikipediaソースを 75% / 25%（seed 42） |

> 以下の各ステップは、リポジトリルート `NERvsQA/` から実行します（各コードブロック冒頭の `cd` はルート基準のパスです。続けて実行する場合は次のステップ前にルートへ戻ってください）。

### 1. データ変換・フィルタリング（create_dataset/code で実行）

```bash
cd create_dataset/code
python convert_ner_to_squad.py
python filter_squad.py \
    --excluded_file ../dataset/excluded_train.json \
    --input ../dataset/squad_v2_train.json \
    --output ../dataset/squad_v2_train_filtered.json
python filter_squad.py \
    --excluded_file ../dataset/excluded_validation.json \
    --input ../dataset/squad_v2_validation.json \
    --output ../dataset/squad_v2_validation_filtered.json
```

`filter_squad.py` は NER 側で BERT 境界不整合により除外されたエンティティに対応する QA エントリを削除し、両アプローチの学習エンティティ集合を揃えます（train 9,776 件 / val 3,354 件）。

### 2. QA学習

NER2QAデータは `is_impossible: true` を含むSQuAD v2形式のため、`--version_2_with_negative` フラグが必要です。

（`run_squad.py` は `JSQUAD/code/` から実行することを前提としています。`--train_file` / `--predict_file` にはリポジトリルートからの相対パスではなく、実行ディレクトリからの相対パスを指定してください。）

```bash
cd JSQUAD/code
python run_squad.py \
    --model_type bert \
    --model_name_or_path cl-tohoku/bert-base-japanese-v2 \
    --do_train \
    --do_eval \
    --version_2_with_negative \
    --max_seq_length 384 \
    --per_gpu_train_batch_size 8 \
    --learning_rate 3e-5 \
    --num_train_epochs 2 \
    --train_file ../../create_dataset/dataset/squad_v2_train_filtered.json \
    --predict_file ../../create_dataset/dataset/squad_v2_validation_filtered.json \
    --output_dir ../model/20260630 \
    --overwrite_output_dir \
    --threads 4
```

### 主要オプションの違い（JSQuAD vs NER2QA）

| オプション | JSQuAD | NER2QA |
|---|---|---|
| `--version_2_with_negative` | 不要 | **必須** |
| `--data_dir` | なし（カレントDir） | なし（カレントDir） |
| `--train_file` | `JSQuAD_train.json` | `../../create_dataset/dataset/squad_v2_train_filtered.json` |
| `--predict_file` | `JSQuAD_validation.json` | `../../create_dataset/dataset/squad_v2_validation_filtered.json` |

## 推論の実行
学習済みのモデル（`tmp/JSQuAD_/checkpoint-52500` など）を利用してQAタスクの推論を行うには、`demo.py` を実行します。
```bash
python demo.py
```

## 評価の実行（カテゴリ別・NER2QA）

学習済みモデルを使用して、質問文（NERのカテゴリ相当）ごとの Precision, Recall, F1 値を計算するには `eval_model.py` を実行します。
このスクリプトは、指定されたモデル（checkpoint）と評価データを用いて推論から評価までを一気通貫で行います。

`JSQUAD/code` で実行します（リポジトリルートから）。

```bash
cd JSQUAD/code
python eval_model.py \
    --eval_file ../../create_dataset/dataset/squad_v2_validation_filtered.json \
    --model_dir ../model/20260630/checkpoint-10000
```

### eval_model.py のオプション

| オプション | 必須 | 説明 |
|---|---|---|
| `--eval_file` | Yes | 評価用データファイル（例: `../../create_dataset/dataset/squad_v2_validation_filtered.json`） |
| `--model_dir` | Yes | 評価対象の学習済みモデル(checkpoint)のパス |

