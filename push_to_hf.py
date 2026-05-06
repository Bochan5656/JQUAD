from huggingface_hub import HfApi

# アップロードするモデルのローカルパス
local_dir = "/home/ishimaru/JQUAD/tmp/JSQuAD_/checkpoint-52500"

# Hugging Face上のリポジトリ名（例: "Bochan5656/JQUAD-bert-qa"）
# ※ご自身のユーザー名と任意のリポジトリ名に変更してください
repo_id = "YOUR_HUGGINGFACE_USERNAME/YOUR_MODEL_NAME"

print(f"Uploading model to https://huggingface.co/{repo_id} ...")

api = HfApi()

# リポジトリが存在しない場合は作成
api.create_repo(repo_id=repo_id, exist_ok=True)

# フォルダごとアップロード
api.upload_folder(
    folder_path=local_dir,
    repo_id=repo_id,
    commit_message="Add finetuned BERT QA model (checkpoint-52500)"
)

print("Upload completed successfully!")
