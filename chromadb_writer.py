import os
from dotenv import load_dotenv
import chromadb
from google import genai

load_dotenv()

def load_documents(docs_path):
    """data/docs/配下のMarkdownファイルを読み込む"""
    documents = []
    if not os.path.exists(docs_path):
        print(f"❌ ディレクトリが見つかりません: {docs_path}")
        return []
    
    for filename in os.listdir(docs_path):
        if filename.endswith(".md"):
            filepath = os.path.join(docs_path, filename)
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()
                documents.append({
                    "id": filename,
                    "content": content,
                    "filename": filename
                })
    return documents

def main():
    print("📂 ドキュメントを読み込み中...")
    docs = load_documents("data/docs")
    if not docs:
        return

    # 1. 新しい GenAI クライアントの初期化
    client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

    # 2. ChromaDBの初期化
    chroma_client = chromadb.PersistentClient(path="./chroma_db")
    
    # 既存のコレクションを削除して作り直す（次元数の不整合を防ぐため推奨）
    try:
        chroma_client.delete_collection("company_docs")
    except:
        pass

    collection = chroma_client.create_collection(name="company_docs")

    print("📝 ドキュメントをベクトル化して保存中...")
    for doc in docs:
        # 3. 新しいライブラリでテキストをベクトル化
        embed_response = client.models.embed_content(
            model="text-embedding-004",
            contents=doc["content"]
        )
        vector = embed_response.embeddings[0].values

        # 4. 手動で作成したベクトルを渡して保存
        collection.upsert(
            ids=[doc["id"]],
            embeddings=[vector],      # ここに計算したベクトルを入れる
            documents=[doc["content"]],
            metadatas=[{"filename": doc["filename"]}]
        )
        print(f"   ✅ {doc['filename']} を保存しました")

    print(f"🎉 完了！現在の総ドキュメント数: {collection.count()}")

if __name__ == "__main__":
    main()