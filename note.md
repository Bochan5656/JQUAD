# BERTを用いた質問応答（QA）タスクの仕組みと学習・推論のプロセス

`run_squad.py` などのスクリプトで実装されている、BERTを用いた質問応答（QA: Question Answering）タスクの仕組みについて解説します。
BERTのQAタスクは、与えられたテキストの中から答えを見つけ出す**「抽出型（Extractive QA）」**というアプローチを取ります。

---

## 1. QAタスクの基本概念
BERTにおけるQAタスクは、「自由記述で答えを生成する」のではなく、**「与えられた文脈（Context）のどこからどこまでが答えか（開始位置と終了位置）を当てる」**という分類問題として定式化されます。

- **入力:** 「質問（Question）」と「文脈（Context）」のペア
- **出力:** 文脈中の回答の「開始トークン位置（start_position）」と「終了トークン位置（end_position）」

---

## 2. データの前処理（入力データの作り方）
`run_squad.py` では `squad_convert_examples_to_features` という関数を使って、文章をBERTが理解できる形式（テンソル）に変換します。

### 入力テキストの結合
質問と文脈は、特殊トークン（`[CLS]` と `[SEP]`）を使って1つのシーケンスに結合されます。
> `[CLS] 質問のトークン列 [SEP] 文脈のトークン列 [SEP]`

### モデルに入力される主な特徴量（Features）
1. **`input_ids`**: テキストを単語やサブワードに分割（トークン化）し、IDに変換したもの。
2. **`token_type_ids`** (Segment IDs): どこまでが質問で、どこからが文脈かを区別するためのID。（質問部分＝0、文脈部分＝1）
3. **`attention_mask`**: 意味のあるトークン（1）と、長さを揃えるためのパディングトークン（0）を区別する。
4. **`start_positions` / `end_positions`**: （※学習時のみ）正解となる答えが、入力シーケンスの何番目のトークンから始まり、何番目で終わるかを示す正解ラベル。

---

## 3. 学習（Training）のプロセス
`run_squad.py` の `train()` 関数では、以下のように学習が進みます。

1. **順伝播（Forward Pass）**
   モデルに `input_ids` や `attention_mask` と共に、正解ラベルである `start_positions` と `end_positions` を渡します。
2. **ロジット（Logits）の出力**
   モデルは、文脈中の**すべてのトークンに対して**「ここが開始位置であるスコア（`start_logits`）」と「ここが終了位置であるスコア（`end_logits`）」を出力します。
3. **損失（Loss）の計算と重みの更新**
   出力されたスコアと、実際の正解位置（`start_positions`, `end_positions`）を比較し、誤差（CrossEntropy Loss）を計算します。開始位置と終了位置それぞれのLossの平均が最終的なLossとなり、これをもとにモデルの重み（パラメータ）を最適化します。

---

## 4. 推論・評価（Inference / Evaluation）のプロセス
`run_squad.py` の `evaluate()` 関数では、未知のデータに対して予測を行います。学習時とは異なり、正解の位置情報は与えられません。

1. **スコアの算出**
   モデルに質問と文脈を与えると、各トークンに対する `start_logits` と `end_logits` が返ってきます。
2. **最適な組み合わせの探索**
   `transformers.data.metrics.squad_metrics` の `compute_predictions_logits` という関数内で、最適な答えを探索します。
   - すべてのトークンの組み合わせの中から、「開始スコア + 終了スコア」が最も高くなる組み合わせを探します。
   - この時、「終了位置が開始位置より前になっていないか」「答えの長さが制限（`max_answer_length`）を超えていないか」などのルールに基づいて、不正な回答を除外します。
3. **テキストへの復元**
   最もスコアが高く、かつルールを満たす開始・終了位置のインデックスを取得し、それを元の文字列（テキスト）にデコード（復元）して最終的な予測回答とします。

---

## 5. まとめ
先ほど `JSQuAD.py` で作成した手動の推論コードは、まさにこの「推論プロセス」の簡易版です。
```python
# モデルが各トークンの確率（Logits）を出力
outputs = model(**inputs)

# 確率が最大のインデックス（位置）を取得
start_index = torch.argmax(outputs.start_logits)
end_index = torch.argmax(outputs.end_logits)

# インデックスを元にトークンを切り出し、文字列に復元
predict_answer_tokens = inputs.input_ids[0, start_index : end_index + 1]
answer = tokenizer.decode(predict_answer_tokens)
```
QAタスクでは、複雑なテキスト生成を行っているわけではなく、「文脈の中から正解の範囲（スパン）をスコアリングして切り出している」というのが最大のポイントです。
