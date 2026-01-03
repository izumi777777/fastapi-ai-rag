import chromadb
from dotenv import load_dotenv
import os
from google import genai

# 環境変数の読み込み
load_dotenv()

def check_chroma_content():
    print("🔎 ChromaDBの中身を確認します...\n")

    # 1. クライアントの初期化
    client = chromadb.PersistentClient(path="./chroma_db")

    # 2. 新しい GenAI クライアントの準備
    api_key = os.getenv("GOOGLE_API_KEY")
    genai_client = genai.Client(api_key=api_key)

    # 3. コレクションを取得（Embedding関数を指定せずに取得）
    try:
        collection = client.get_collection(name="company_docs")
    except ValueError:
        print("❌ コレクションが見つかりません。")
        return

    # --- ① データ件数の確認 ---
    count = collection.count()
    print(f"📊 保存されているドキュメント総数: {count} 件")
    print("-" * 50)

    # --- ② データの覗き見 (Peek) ---
    results = collection.peek(limit=3) 

    if count > 0:
        for i in range(len(results['ids'])):
            print(f"📄 ID: {results['ids'][i]}")
            print(f"   Metadatas: {results['metadatas'][i]}")
            content_preview = results['documents'][i][:100].replace('\n', ' ')
            print(f"   Content: {content_preview}...") 
            print("-" * 30)
    else:
        print("⚠️ データが空です。")

    # --- ③ 検索テスト ---
    print("\n🧪 検索テストを実行します...")
    query_text = "有給休暇は何日もらえますか？"
    
    # 3a. 質問文を自前でベクトル化
    embed_response = genai_client.models.embed_content(
        model="text-embedding-004",
        contents=query_text
    )
    query_vector = embed_response.embeddings[0].values

    # 3b. ベクトルを使って検索
    query_results = collection.query(
        query_embeddings=[query_vector],
        n_results=1
    )

    if query_results['documents'] and len(query_results['documents'][0]) > 0:
        print(f"Q: {query_text}")
        print(f"A (最も近い資料): {query_results['documents'][0][0][:100]}...")
        print(f"  (ファイル名: {query_results['metadatas'][0][0]['filename']})")
    else:
        print("検索結果なし")

if __name__ == "__main__":
    check_chroma_content()