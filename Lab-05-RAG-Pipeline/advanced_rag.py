import re
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
from langchain_core.messages import SystemMessage, HumanMessage

from ingest import get_vectorstore
from rag_pipeline import llm, reranker

SYSTEM_PROMPT = """You are a University AI Assistant.
Answer using only the given context. Cite sources like [Source 1].
If the answer is not in the context, say it is not available."""


def words(text):
    return re.findall(r"\w+", text.lower())


# 1. Dense search (embeddings)
def dense_search(query):
    return get_vectorstore().similarity_search(query, k=10)


# 2. BM25 keyword search
def bm25_search(query):
    data = get_vectorstore().get()
    texts = data["documents"]
    metas = data["metadatas"]
    bm25 = BM25Okapi([words(t) for t in texts])
    scores = bm25.get_scores(words(query))
    best = sorted(range(len(texts)), key=lambda i: scores[i], reverse=True)[:10]
    return [Document(page_content=texts[i], metadata=metas[i]) for i in best]


# 3. Combine result lists with Reciprocal Rank Fusion
def rrf(lists):
    scores = {}
    docs = {}
    for results in lists:
        for rank, doc in enumerate(results):
            scores[doc.page_content] = scores.get(doc.page_content, 0) + 1 / (60 + rank)
            docs[doc.page_content] = doc
    best = sorted(scores, key=scores.get, reverse=True)
    return [docs[text] for text in best]


# 4. Reranking with the cross-encoder
def rerank(question, docs, top=4):
    scores = reranker.predict([(question, d.page_content) for d in docs])
    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    return [d for d, s in ranked[:top] if s > 0.1]


# 5. Contextual compression: keep only related sentences
def compress(question, doc):
    sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n", doc.page_content) if len(s) > 20]
    if len(sentences) < 3:
        return doc
    scores = reranker.predict([(question, s) for s in sentences])
    kept = [s for s, score in zip(sentences, scores) if score > 0.1]
    if not kept:
        kept = sentences[:2]
    return Document(page_content=" ".join(kept), metadata=doc.metadata)


def ask_advanced(question, hybrid=True, expansion=False, hyde=False,
                 multihop=False, compression=True):
    steps = []
    queries = [question]

    # Query expansion
    if expansion:
        text = llm.invoke("Write 3 other ways to ask this question. One per line, no numbers.\n"
                          + question).content
        new_queries = [q.strip() for q in text.split("\n") if q.strip()][:3]
        queries += new_queries
        steps.append("Query expansion: " + " | ".join(new_queries))

    # HyDE
    if hyde:
        fake_answer = llm.invoke("Write a short paragraph that answers this question: "
                                 + question).content
        queries.append(fake_answer)
        steps.append("HyDE passage: " + fake_answer[:200] + "...")

    # Retrieve for every query, then combine
    lists = []
    for q in queries:
        lists.append(dense_search(q))
        if hybrid:
            lists.append(bm25_search(q))
    docs = rerank(question, rrf(lists)[:15])
    steps.append(("Hybrid search (BM25 + dense)" if hybrid else "Dense search")
                 + f", {len(queries)} queries, {len(docs)} chunks after reranking")

    # Multi-hop: ask the LLM what is still missing and search again
    if multihop and docs:
        found = "\n".join(d.page_content[:300] for d in docs)
        follow = llm.invoke(f"Question: {question}\nFound so far:\n{found}\n\n"
                            "Write ONE search query for any missing information, "
                            "or write NONE if nothing is missing.").content.strip()
        if "NONE" not in follow.upper():
            extra = rerank(follow, rrf([dense_search(follow), bm25_search(follow)]), top=2)
            docs += [d for d in extra if d not in docs]
            steps.append("Multi-hop follow-up query: " + follow)
        else:
            steps.append("Multi-hop: no follow-up needed")

    if not docs:
        return {"answer": "I could not find this in the university documents.",
                "sources": [], "steps": steps}

    # Contextual compression
    if compression:
        before = sum(len(d.page_content) for d in docs)
        docs = [compress(question, d) for d in docs]
        after = sum(len(d.page_content) for d in docs)
        steps.append(f"Contextual compression: {before} -> {after} characters")

    # Build the prompt and generate the answer
    context = ""
    sources = []
    for i, d in enumerate(docs, start=1):
        name = d.metadata.get("filename", "document")
        page = d.metadata.get("page", 0) + 1
        context += f"[Source {i}] ({name}, page {page})\n{d.page_content}\n\n"
        sources.append({"document": name, "page": page})

    answer = llm.invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Context:\n{context}\nQuestion: {question}"),
    ]).content

    return {"answer": answer, "sources": sources, "steps": steps}