"""
反復1問1答SQuADデータ対応QA評価スクリプト。

QAペアのID形式: "<curid>::<type>::<step>"
  - (curid, type) ごとにグループ化し、全文contextでモデルを反復推論
  - グループ内のanswerable qaの回答集合を正解集合として TP/FP/FN を集計
  - カテゴリ（エンティティタイプ/質問文）別に Precision / Recall / F1 を出力

使用方法:
  conda run -n squad python eval_model.py \\
      --eval_file ../../create_dataset/dataset/squad_v2_validation_filtered.json \\
      --model_dir /path/to/checkpoint
"""

import json
import os
import argparse
import sys
import unicodedata
import datetime
from collections import defaultdict
import torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
from tqdm import tqdm

# NER / QA の評価出力フォーマットを統一するための共通定義 -----------------
# 8エンティティ種別。NER・QA双方でこの順序・名称でカテゴリを並べる。
CATEGORY_ORDER = [
    "人名", "法人名", "政治的組織名", "その他の組織名",
    "地名", "施設名", "製品名", "イベント名",
]


def _disp_width(s):
    """全角文字を2幅として数えた表示幅を返す。"""
    return sum(2 if unicodedata.east_asian_width(c) in ("W", "F") else 1 for c in str(s))


def _pad(s, width):
    """表示幅basisで左詰めパディングする。"""
    s = str(s)
    return s + " " * max(0, width - _disp_width(s))


def _format_row(cat, p, r, f, sup, tp, fp, fn):
    return (
        f"{_pad(cat, 20)} | {p:>9.4f} | {r:>9.4f} | {f:>9.4f} | "
        f"{sup:>8d} | {tp:>6d} | {fp:>6d} | {fn:>6d}"
    )


def print_results_table(per_category_rows, overall_row, extra_lines=None):
    """NER / QA 共通の評価結果テーブルを出力する。

    per_category_rows / overall_row はいずれも
    [category, precision, recall, f1, support, tp, fp, fn] の並び。
    extra_lines は表の下に追加表示する補足行（アプローチ固有指標など）。
    """
    TOTAL_W = 94
    print("\n========== 評価結果 (カテゴリ別) ==========")
    header = (
        f"{_pad('Category', 20)} | {'Precision':>9} | {'Recall':>9} | "
        f"{'F1':>9} | {'Support':>8} | {'TP':>6} | {'FP':>6} | {'FN':>6}"
    )
    print(header)
    print("-" * TOTAL_W)
    for row in per_category_rows:
        print(_format_row(*row))
    print("-" * TOTAL_W)
    print(_format_row(*overall_row))
    if extra_lines:
        for line in extra_lines:
            print(line)
    print("=" * TOTAL_W)

ENTITY_TYPE_TO_QUESTION = {
    "人名": "文中の人名（Person）は何ですか？",
    "法人名": "文中の法人名（Corporation）は何ですか？",
    "政治的組織名": "文中の政治的組織名（Political Organization）は何ですか？",
    "その他の組織名": "文中のその他の組織名（Other Organization）は何ですか？",
    "地名": "文中の地名（Location）は何ですか？",
    "施設名": "文中の施設名（Facility）は何ですか？",
    "製品名": "文中の製品名（Product）は何ですか？",
    "イベント名": "文中のイベント名（Event）は何ですか？",
}

MAX_ANSWERS = 30


def extract_answers_iteratively(model, tokenizer, question, full_context, device):
    """
    全文contextに対して反復的に回答を抽出する。
    CLS (index=0) が選ばれるか end < start になった時点で停止。
    """
    pred_answers = []
    context_offset = 0
    remaining_context = full_context

    while len(pred_answers) < MAX_ANSWERS and remaining_context.strip():
        inputs = tokenizer(
            question,
            remaining_context,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        start_index = torch.argmax(outputs.start_logits).item()
        end_index = torch.argmax(outputs.end_logits).item()

        if start_index == 0 or end_index < start_index:
            break

        pred_tokens = inputs["input_ids"][0, start_index : end_index + 1]
        pred_answer = tokenizer.decode(pred_tokens, skip_special_tokens=True)
        pred_answer = pred_answer.replace(" ", "").replace("[SEP]", "").replace("[CLS]", "").strip()

        if not pred_answer:
            break

        pred_answers.append(pred_answer)

        # remainingcontext内でpred_answerの終端を探してオフセットを更新
        match_end = -1
        for i in range(len(remaining_context)):
            j, k = 0, i
            while j < len(pred_answer) and k < len(remaining_context):
                if remaining_context[k] == pred_answer[j]:
                    j += 1
                    k += 1
                elif remaining_context[k] in [" ", "　", "\t", "\n"]:
                    k += 1
                else:
                    break
            if j == len(pred_answer):
                match_end = k
                break

        if match_end == -1 or match_end == 0 or match_end >= len(remaining_context):
            break

        context_offset += match_end
        remaining_context = full_context[context_offset:]

    return pred_answers


def load_grouped_data(eval_file):
    """
    反復1問1答SQuADデータを (curid, type) ごとにグループ化して読み込む。

    各グループ:
      - full_context: step=0のcontext（最長 = 全文）
      - question: 質問文（= エンティティタイプに対応）
      - gold_answers: answerable qaの回答テキストリスト（重複保持）
      - ent_type: エンティティタイプ名
    """
    with open(eval_file, "r", encoding="utf-8") as f:
        eval_data = json.load(f)

    # IDが "<curid>::<type>::<step>" 形式かチェック
    # 旧形式（UUID）の場合は単純なフラットリストとして扱う
    sample_id = None
    for article in eval_data["data"]:
        for para in article["paragraphs"]:
            for qa in para["qas"]:
                sample_id = qa["id"]
                break
            if sample_id:
                break
        if sample_id:
            break

    is_new_format = sample_id and "::" in sample_id

    if is_new_format:
        # 新形式: (curid, type) グループ化
        groups = {}  # (curid, ent_type) -> dict
        for article in eval_data["data"]:
            for para in article["paragraphs"]:
                context = para["context"]
                for qa in para["qas"]:
                    parts = qa["id"].split("::")
                    if len(parts) < 3:
                        continue
                    curid, ent_type, step_str = parts[0], parts[1], parts[2]
                    step = int(step_str)
                    key = (curid, ent_type)

                    if key not in groups:
                        groups[key] = {
                            "full_context": context,  # step=0が全文
                            "question": qa["question"],
                            "gold_answers": [],
                            "ent_type": ent_type,
                        }

                    if step == 0:
                        # step=0のcontextが全文
                        groups[key]["full_context"] = context

                    if not qa["is_impossible"]:
                        for ans in qa.get("answers", []):
                            groups[key]["gold_answers"].append(ans["text"])

        return list(groups.values()), True
    else:
        # 旧形式: フラットに処理（1QA=1グループ）
        groups = []
        for article in eval_data["data"]:
            for para in article["paragraphs"]:
                context = para["context"]
                for qa in para["qas"]:
                    gold = [a["text"] for a in qa.get("answers", [])]
                    ent_type = None
                    q = qa["question"]
                    for t, qtext in ENTITY_TYPE_TO_QUESTION.items():
                        if qtext == q:
                            ent_type = t
                            break
                    groups.append({
                        "full_context": context,
                        "question": q,
                        "gold_answers": gold,
                        "ent_type": ent_type,
                        "is_impossible": qa.get("is_impossible", False),
                    })
        return groups, False


def evaluate(eval_file, model_dir):
    model_dir = os.path.abspath(model_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"モデルを読み込んでいます: {model_dir} (device={device})")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForQuestionAnswering.from_pretrained(model_dir)
    model.to(device)
    model.eval()

    print(f"評価データを読み込んでいます: {eval_file}")
    groups, is_new_format = load_grouped_data(eval_file)
    print(f"  グループ数（(curid,type)単位）: {len(groups)}")
    print(f"  データ形式: {'反復1問1答（新形式）' if is_new_format else '旧形式（1QA複数answer）'}")

    # カテゴリ別集計
    category_metrics = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    total_tp = total_fp = total_fn = 0
    MAX_DET = 10
    tp_detections = []
    fp_detections = []
    fn_detections = []

    for group in tqdm(groups):
        question = group["question"]
        # 集計カテゴリは NER と揃えてエンティティ型名にする（取れない場合は質問文）
        category = group.get("ent_type") or question
        full_context = group["full_context"]
        gold_answers_raw = group["gold_answers"]

        # 正規化
        gold_answers = [
            a.replace(" ", "").replace("[SEP]", "").replace("[CLS]", "").strip()
            for a in gold_answers_raw
        ]

        if not full_context.strip():
            # contextが空: 予測なし
            if gold_answers:
                fn = len(gold_answers)
                category_metrics[category]["fn"] += fn
                total_fn += fn
                for fn_ans in gold_answers:
                    if len(fn_detections) < MAX_DET:
                        fn_detections.append({
                            "category": category,
                            "question": question,
                            "answer": fn_ans,
                            "gold_answers": gold_answers,
                            "context_snippet": "",
                        })
            continue

        if not gold_answers:
            # 正解なしグループ: モデルが何か抽出したらFP
            pred_answers = extract_answers_iteratively(
                model, tokenizer, question, full_context, device
            )
            if pred_answers:
                fp = len(pred_answers)
                category_metrics[category]["fp"] += fp
                total_fp += fp
                snippet = full_context[:200].replace("\n", " ")
                for fp_ans in pred_answers:
                    if len(fp_detections) < MAX_DET:
                        fp_detections.append({
                            "category": category,
                            "question": question,
                            "answer": fp_ans,
                            "gold_answers": gold_answers,
                            "context_snippet": snippet,
                        })
            continue

        pred_answers = extract_answers_iteratively(
            model, tokenizer, question, full_context, device
        )

        # 集合突合: TP/FP/FN
        matched_preds = set()
        matched_golds = set()
        for gi, gold in enumerate(gold_answers):
            for pi, pred in enumerate(pred_answers):
                if pi not in matched_preds and pred == gold:
                    matched_preds.add(pi)
                    matched_golds.add(gi)
                    break

        tp = len(matched_golds)
        fp = len(pred_answers) - len(matched_preds)
        fn = len(gold_answers) - len(matched_golds)

        category_metrics[category]["tp"] += tp
        category_metrics[category]["fp"] += fp
        category_metrics[category]["fn"] += fn
        total_tp += tp
        total_fp += fp
        total_fn += fn

        snippet = full_context[:200].replace("\n", " ")

        for pi in matched_preds:
            if len(tp_detections) < MAX_DET:
                tp_detections.append({
                    "category": category,
                    "question": question,
                    "answer": pred_answers[pi],
                    "gold_answers": gold_answers,
                    "context_snippet": snippet,
                })

        for pi in range(len(pred_answers)):
            if pi not in matched_preds and len(fp_detections) < MAX_DET:
                fp_detections.append({
                    "category": category,
                    "question": question,
                    "answer": pred_answers[pi],
                    "gold_answers": gold_answers,
                    "context_snippet": snippet,
                })

        for gi in range(len(gold_answers)):
            if gi not in matched_golds and len(fn_detections) < MAX_DET:
                fn_detections.append({
                    "category": category,
                    "question": question,
                    "answer": gold_answers[gi],
                    "gold_answers": gold_answers,
                    "context_snippet": snippet,
                })

    # 結果出力（NER と共通のテーブルフォーマット）
    def _metrics_row(cat):
        m = category_metrics[cat]
        tp, fp, fn = m["tp"], m["fp"], m["fn"]
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        support = tp + fn
        return [cat, precision, recall, f1, support, tp, fp, fn]

    # CATEGORY_ORDER順に並べ、その後に未知カテゴリを追加
    per_category_rows = []
    for cat in CATEGORY_ORDER:
        if cat in category_metrics:
            per_category_rows.append(_metrics_row(cat))
    for cat in sorted(category_metrics):
        if cat not in CATEGORY_ORDER:
            per_category_rows.append(_metrics_row(cat))

    total_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    total_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    total_f1 = 2 * total_precision * total_recall / (total_precision + total_recall) if (total_precision + total_recall) > 0 else 0.0
    total_golds_all = total_tp + total_fn
    overall_row = ["Overall", total_precision, total_recall, total_f1,
                   total_golds_all, total_tp, total_fp, total_fn]

    print_results_table(per_category_rows, overall_row)

    # 検出レポートをファイルへ出力（TP/FP/FN 各10件）
    false_det_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../logs/false_detection")
    os.makedirs(false_det_dir, exist_ok=True)
    false_det_path = os.path.join(false_det_dir, "false_detection.txt")

    def _write_section(fout, title, entries, answer_label):
        fout.write(f"\n{'=' * 50}\n")
        fout.write(f"{title}（{len(entries)}件）\n")
        fout.write(f"{'=' * 50}\n")
        for idx, det in enumerate(entries, 1):
            fout.write(f"[{idx}]\n")
            fout.write(f"  カテゴリ : {det['category']}\n")
            fout.write(f"  質問     : {det['question']}\n")
            fout.write(f"  {answer_label}: {det['answer']}\n")
            fout.write(f"  正解一覧  : {', '.join(det['gold_answers'])}\n")
            fout.write(f"  文脈(先頭200字): {det['context_snippet']}\n\n")

    with open(false_det_path, "w", encoding="utf-8") as fout:
        fout.write("=== QA 検出レポート（TP/FP/FN 各先頭10件）===\n")
        fout.write(f"出力日時: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        _write_section(fout, "TP（正しく検出）", tp_detections, "予測（正）")
        _write_section(fout, "FP（過剰検出）", fp_detections, "予測（誤）")
        _write_section(fout, "FN（未検出）", fn_detections, "未検出正解")
        fout.write(f"\n合計: TP {len(tp_detections)}件, FP {len(fp_detections)}件, FN {len(fn_detections)}件（各先頭10件のみ）\n")

    print(f"\n検出レポートを出力しました: {false_det_path}（TP {len(tp_detections)}件, FP {len(fp_detections)}件, FN {len(fn_detections)}件）")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="QA評価（反復1問1答）")
    parser.add_argument("--eval_file", type=str, required=True,
                        help="評価用SQuADデータ (例: ../NER2QA/squad_v2_validation.json)")
    parser.add_argument("--model_dir", type=str, required=True,
                        help="学習済みモデルのパス (例: tmp/NERvsQA)")
    args = parser.parse_args()
    evaluate(args.eval_file, args.model_dir)
