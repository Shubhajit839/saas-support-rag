from dotenv import load_dotenv
from langchain_groq import ChatGroq

from app.retriever import search

load_dotenv()
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0, max_retries=3)

PROMPT = """You are a technical support assistant for Supabase.
Answer using only the context below. Cite sources as [1], [2].
If the context does not contain the answer, reply exactly:
I don't know based on the documentation.
Every answer that uses the context must include citation numbers like [1] after the facts they support.

Context:
{context}

Question: {question}"""


def answer(question):
    docs = search(question)
    context = "\n\n".join(f"[{i}] {d.page_content}" for i, d in enumerate(docs, 1))
    reply = llm.invoke(PROMPT.format(context=context, question=question))
    return reply.content, [d.metadata["source"] for d in docs]


if __name__ == "__main__":
    while question := input("\nQuestion (Enter to quit): ").strip():
        text, sources = answer(question)
        print("\n" + text)
        for i, source in enumerate(sources, 1):
            print(f"[{i}] {source}")