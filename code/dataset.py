# 日本語のデータセットの内容を確認
import json
from datasets import load_dataset

dataset = load_dataset("sbintuitions/JSQuAD")

print("--- データセットの構造 ---")
print(dataset)

print("\n--- 訓練データの最初の1件 ---")
print(dataset["train"][0])

def to_squad(ds):
    data = []
    for item in ds:
        answers = []
        for text, start in zip(item["answers"]["text"], item["answers"]["answer_start"]):
            answers.append({"text": text, "answer_start": start})
            
        data.append({
            "title": item.get("title", ""),
            "paragraphs": [{
                "context": item["context"],
                "qas": [{
                    "question": item["question"],
                    "id": item["id"],
                    "answers": answers,
                    "is_impossible": item.get("is_impossible", False)
                }]
            }]
        })
    return {"version": "v1.1", "data": data}

with open("JSQuAD_train.json", "w", encoding="utf-8") as f:
    json.dump(to_squad(dataset["train"]), f, ensure_ascii=False, indent=2)
    
with open("JSQuAD_validation.json", "w", encoding="utf-8") as f:
    json.dump(to_squad(dataset["validation"]), f, ensure_ascii=False, indent=2)