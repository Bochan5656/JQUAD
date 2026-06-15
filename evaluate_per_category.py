"""
反復1問1答SQuADデータ対応QA評価スクリプト。

QAペアのID形式: "<curid>::<type>::<step>"
  - (curid, type) ごとにグループ化し、全文contextでモデルを反復推論
  - グループ内のanswerable qaの回答集合を正解集合として TP/FP/FN を集計
  - カテゴリ（エンティティタイプ/質問文）別に Precision / Recall / F1 を出力
  - 結果を wandb でログ

使用方法:
  conda run -n squad python evaluate_per_category.py \\
      --eval_file ../NER2QA/squad_v2_validation.json \\
      --model_dir tmp/NERvsQA
"""

import json
import os
import argparse
import sys
from collections import defaultdict
import torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
from tqdm import tqdm

os.environ.setdefault("WANDB_API_KEY", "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")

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
    try:
        import wandb
        run = wandb.init(
            project="NERvsQA",
            name="QA",
            config={"eval_file": eval_file, "model_dir": model_dir},
        )
        use_wandb = True
    except Exception as e:
        print(f"[wandb] 初期化失敗（スキップ）: {e}")
        use_wandb = False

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

    for group in tqdm(groups):
        question = group["question"]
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
                category_metrics[question]["fn"] += fn
                total_fn += fn
            continue

        if not gold_answers:
            # 正解なしグループ: モデルが何か抽出したらFP
            pred_answers = extract_answers_iteratively(
                model, tokenizer, question, full_context, device
            )
            if pred_answers:
                fp = len(pred_answers)
                category_metrics[question]["fp"] += fp
                total_fp += fp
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

        category_metrics[question]["tp"] += tp
        category_metrics[question]["fp"] += fp
        category_metrics[question]["fn"] += fn
        total_tp += tp
        total_fp += fp
        total_fn += fn

    # 結果出力
    print("\n========== 評価結果 (カテゴリ/質問文別) ==========")
    print(f"{'Category (Question)':<46} | {'Precision':>9} | {'Recall':>6} | {'F1':>8} | {'正解数':>6} | {'TP':>8} | {'FP':>8} | {'FN':>8}")
    print("-" * 120)

    wandb_rows = []
    for category, metrics in sorted(category_metrics.items()):
        tp, fp, fn = metrics["tp"], metrics["fp"], metrics["fn"]
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        total_golds = tp + fn
        cat_str = category + " " * max(0, 44 - len(category) * 2)
        print(f"{cat_str} | {precision:9.4f} | {recall:6.4f} | {f1:8.4f} | {total_golds:6d} | {tp:8d} | {fp:8d} | {fn:8d}")
        wandb_rows.append([category, precision, recall, f1, total_golds, tp, fp, fn])

    print("-" * 120)
    total_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    total_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    total_f1 = 2 * total_precision * total_recall / (total_precision + total_recall) if (total_precision + total_recall) > 0 else 0.0
    total_golds_all = total_tp + total_fn
    print(f"{'Overall (全体)':<46} | {total_precision:9.4f} | {total_recall:6.4f} | {total_f1:8.4f} | {total_golds_all:6d} | {total_tp:8d} | {total_fp:8d} | {total_fn:8d}")
    print("=" * 120)

    if use_wandb:
        try:
            table = wandb.Table(
                columns=["category", "precision", "recall", "f1", "support", "tp", "fp", "fn"]
            )
            for row in wandb_rows:
                table.add_data(*row)
            wandb.log({
                "qa/overall_precision": total_precision,
                "qa/overall_recall": total_recall,
                "qa/overall_f1": total_f1,
                "qa/total_support": total_golds_all,
                "qa/total_tp": total_tp,
                "qa/total_fp": total_fp,
                "qa/total_fn": total_fn,
                "qa/per_category": table,
            })
            print(f"\n[wandb] ログ完了: {run.url}")
            wandb.finish()
        except Exception as e:
            print(f"[wandb] ログ失敗: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="QA評価（反復1問1答 + wandb）")
    parser.add_argument("--eval_file", type=str, required=True,
                        help="評価用SQuADデータ (例: ../NER2QA/squad_v2_validation.json)")
    parser.add_argument("--model_dir", type=str, required=True,
                        help="学習済みモデルのパス (例: tmp/NERvsQA)")
    args = parser.parse_args()
    evaluate(args.eval_file, args.model_dir)
