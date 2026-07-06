import os
from transformers import pipeline, AutoTokenizer, AutoModelForQuestionAnswering

# 学習済みモデルのパス（このスクリプトからの相対で JSQUAD/model 配下を参照）
_CODE_DIR = os.path.dirname(os.path.abspath(__file__))
model_name = os.environ.get(
    "QA_MODEL_DIR",
    os.path.join(_CODE_DIR, "..", "model", "JSQuAD_", "checkpoint-52500"),
)

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForQuestionAnswering.from_pretrained(model_name)

qa_pipeline = pipeline(
    "question-answering",
    model=model,
    tokenizer=tokenizer,
    handle_impossible_answer=True,  # SQuAD v2 の no-answer に対応
)

# 推論対象の文脈と質問
context = "田中太郎は東京都にある株式会社AIソリューションに勤めている"
question = "東京にある企業は?"

print("=" * 60)
print(f"入力文脈: {context}")
print(f"質問: {question}")
print("=" * 60)

result = qa_pipeline(question=question, context=context)

print("\n--- QA 結果（生データ）---")
print(result)

print("\n--- 抽出結果 ---")
answer = result.get("answer", "")
score = result.get("score", 0.0)

if answer:
    print(f"  [回答] {answer}  (スコア: {score:.4f})")
else:
    print("  回答は抽出されませんでした。")
