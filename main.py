import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
import chromadb
# embedding_functions のインポートは不要になります
from google import genai

load_dotenv()

app = FastAPI()

# CORS設定
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Google GenAI クライアント
API_KEY = os.getenv("CHROMA_GOOGLE_GENAI_API_KEY")
client = genai.Client(api_key=API_KEY)

# ChromaDBの設定
chroma_client = chromadb.PersistentClient(path="./chroma_db")
# embedding_functionを指定せず、コレクションを取得（手動でベクトルを渡すため）
collection = chroma_client.get_or_create_collection(name="company_docs")

class Question(BaseModel):
    text: str

@app.post("/ask")
def ask_question(question: Question):
    # 1. 質問文をベクトル化（Embedding）する
    # 新しいライブラリの書き方です
    embed_response = client.models.embed_content(
        model="text-embedding-004",
        contents=question.text
    )
    query_vector = embed_response.embeddings[0].values

    # 2. ベクトルを使ってChromaDBから検索
    results = collection.query(
        query_embeddings=[query_vector], # テキストではなくベクトルを渡す
        n_results=2
    )

    if not results["documents"][0]:
        return {"answer": "関連する資料が見つかりませんでした。", "sources": []}

    # 3. コンテキスト整形
    context = "\n\n---\n\n".join(results["documents"][0])

    # 4. プロンプト作成
    system_prompt = """あなたは社内アシスタントです。
提供された資料のみを参照し、資料にないことは「記載がない」と答えてください。
回答の根拠（資料名）を必ず示し、簡潔に回答してください。"""

    user_prompt = f"## 社内資料\n{context}\n\n## 質問\n{question.text}"

    # 5. 回答生成
    response = client.models.generate_content(
        model='gemini-2.0-flash',
        contents=f"{system_prompt}\n\n{user_prompt}",
        config={'temperature': 0.3}
    )

    return {
        "question": question.text,
        "answer": response.text,
        "sources": [meta["filename"] for meta in results["metadatas"][0]]
    }