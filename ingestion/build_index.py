import json
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

lines = Path("data/chunks.jsonl").read_text(encoding="utf-8").splitlines()
chunks = [json.loads(line) for line in lines]

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    encode_kwargs={"normalize_embeddings": True},
)

index = FAISS.from_texts(
    [c["text"] for c in chunks],
    embeddings,
    metadatas=[{"id": c["id"], "title": c["title"], "source": c["source"]} for c in chunks],
)
index.save_local("data/index")

question = "How do I enable Row Level Security on a table?"
for doc in index.similarity_search(question, k=4):
    print("\n---", doc.metadata["source"])
    print(doc.page_content[:300])