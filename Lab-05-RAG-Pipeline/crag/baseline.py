import time

from crag import config
from crag.core import format_docs, get_llm, get_vectorstore, is_abstention

BASELINE_PROMPT = """You are a helpful university assistant. Answer the question using the context below.

Context:
{context}

Question: {question}

Answer:"""


def answer_baseline(question: str, k: int = config.TOP_K) -> dict:
    start = time.perf_counter()
    docs = get_vectorstore().similarity_search(question, k=k)
    prompt = BASELINE_PROMPT.format(context=format_docs(docs), question=question)
    answer = get_llm().invoke(prompt).content.strip()
    return {
        "pipeline": "baseline",
        "answer": answer,
        "docs": docs,
        "abstained": is_abstention(answer),
        "retries": 0,
        "latency": time.perf_counter() - start,
        "trace": {"action": "answered", "attempts": [{"attempt": 0, "query": question, "k": k}]},
    }