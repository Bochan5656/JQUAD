import torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering

# Hugging Faceから、すでに日本語QAタスク用に学習済みのモデルを読み込む
# （ここではBERTの派生であるRoBERTaベースのモデルを使用します）
model_name = "/home/ishimaru/JQUAD/tmp/JSQuAD_/checkpoint-52500"

# TokenizerとModelを手動で読み込む（パイプラインが未対応の場合の代替方法）
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForQuestionAnswering.from_pretrained(model_name)

# AIに与える知識（文脈）と質問
#context = "BERTは、GoogleのJacob Devlinらによって2018年に発表された自然言語処理モデルです。Transformerと呼ばれるアーキテクチャのエンコーダ部分を使用しています。"
#context ="イギリスはリーマンショック直後の2008年10月にイングランド銀行のバランスシートを一気に3倍近く増やした後、2008年11月から2009年3月にかけて段階的に縮小させていった。"
context = "田中太郎は東京都にある株式会社AIソリューションに勤めている"
question = "東京にある企業は?"

# 入力テキストをトークン化してモデルに渡す
inputs = tokenizer(question, context, return_tensors="pt")

with torch.no_grad():
    outputs = model(**inputs)

# 開始位置と終了位置の確率が最も高いインデックスを取得
start_index = torch.argmax(outputs.start_logits)
end_index = torch.argmax(outputs.end_logits)

# 予測されたトークンのIDから実際の文字列をデコード
predict_answer_tokens = inputs.input_ids[0, start_index : end_index + 1]
answer = tokenizer.decode(predict_answer_tokens)

# [SEP] などの特殊トークンが含まれてしまう場合は除去する
answer = answer.replace("[SEP]", "").replace("[CLS]", "").strip()
# サブワードの ## を取り除く（必要に応じて）
answer = answer.replace(" ", "").replace("##", "")

print(f"質問: {question}")
print(f"回答: {answer}")