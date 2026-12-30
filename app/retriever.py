import re

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    encode_kwargs={"normalize_embeddings": True},
)
index = FAISS.load_local("data/index", embeddings, allow_dangerous_deserialization=True)
docs = list(index.docstore._dict.values())
reranker = None


def tokenize(text):
    return re.findall(r"[a-z0-9_]+", text.lower())


bm25 = BM25Okapi([tokenize(d.page_content) for d in docs])


def search(question, k=4, mode="dense"):
    dense = index.similarity_search(question, k=20)
    if mode == "dense":
        return dense[:k]
    scores = bm25.get_scores(tokenize(question))
    best = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)[:20]
    keyword = [docs[i] for i in best]

    fused, lookup = {}, {}
    for ranking in (dense, keyword):
        for rank, doc in enumerate(ranking, 1):
            key = doc.metadata["id"]
            fused[key] = fused.get(key, 0) + 1 / (60 + rank)
            lookup[key] = doc
    ordered = [lookup[key] for key in sorted(fused, key=fused.get, reverse=True)]
    if mode == "hybrid":
        return ordered[:k]


    global reranker
    if reranker is None:
        reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    relevance = reranker.predict([(question, d.page_content) for d in ordered])
    ranked = sorted(zip(relevance, ordered), key=lambda pair: pair[0], reverse=True)
    return [doc for _, doc in ranked[:k]]