import hashlib
import re
import time

from crag import config
from crag.core import format_docs, get_llm, get_vectorstore, parse_json

GRADE_PROMPT = """You grade whether a document chunk helps answer a question about a university.

Question: {question}

Chunk:
\"\"\"{chunk}\"\"\"

Choose ONE label:
"yes"     = the chunk contains the answer or a key fact needed for it (even if other text is also present)
"partial" = the chunk is on the same topic but does not contain the needed fact
"no"      = the chunk is unrelated to the question

Return JSON only: {{"relevance": "yes" | "partial" | "no", "reason": "<one short sentence>"}}"""

# Small models give unreliable 0-1 numbers but pick between labels well
LABEL_SCORES = {"yes": 1.0, "partial": 0.5, "no": 0.0}

REWRITE_PROMPT = """The search queries below did not retrieve good evidence from a university handbook.
Write ONE new search query for the same question. Use different wording, synonyms,
likely section titles, or official academic terms (module, programme, credits, regulation, etc.).

Original question: {question}
Queries already tried: {tried}

Return JSON only: {{"query": "<new search query>"}}"""

GENERATE_PROMPT = """You are a careful university assistant. Answer ONLY using the evidence below.
Rules:
- Every fact must come from the evidence. Cite sources like [1], [2].
- Do not use outside knowledge and do not guess.
- If the evidence does not contain the answer, reply with exactly: INSUFFICIENT

Evidence:
{context}

Question: {question}

Answer:"""

REGENERATE_PROMPT = """Your previous answer contained claims that are NOT supported by the evidence:
{claims}

Rewrite the answer using ONLY facts stated in the evidence, with citations like [1].
If the evidence cannot answer the question, reply with exactly: INSUFFICIENT

Evidence:
{context}

Question: {question}

Answer:"""

CLAIM_PROMPT = """You check ONE sentence from an answer against evidence from a university document.

Evidence:
{context}

Question: {question}
Sentence: {claim}

Label "yes" if the evidence states this, or the sentence is a faithful paraphrase or summary of
the evidence (describing what the evidence is about also counts as "yes").
Label "no" if the sentence adds facts that are not in the evidence or contradicts it.

Return JSON only: {{"supported": "yes" | "no", "reason": "<one short sentence>"}}"""

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "by", "as", "at", "from",
    "is", "are", "was", "were", "be", "been", "it", "its", "this", "that", "these", "those",
    "which", "who", "what", "has", "have", "had", "their", "they", "there", "also", "such",
}
_CITATION = re.compile(r"\[\d+\]|\([^()]*\.pdf[^()]*\)")
_LEAD_IN = re.compile(r"^(according to|based on)[^,]*,\s*", re.I)
_LIST_MARK = re.compile(r"^(\d+[.)]|[-*•])\s*")


def _key(doc) -> str:
    return hashlib.md5(doc.page_content.encode()).hexdigest()


def grade_chunk(question: str, doc) -> tuple[float, str]:
    raw = get_llm(json_mode=True).invoke(
        GRADE_PROMPT.format(question=question, chunk=doc.page_content)
    ).content
    data = parse_json(raw)
    label = str(data.get("relevance", "no")).strip().lower()
    return LABEL_SCORES.get(label, 0.0), f"{label}: {data.get('reason', '')}"


def retrieval_verdict(scores: list[float]) -> str:
    if not scores:
        return "INCORRECT"
    best = max(scores)
    n_relevant = sum(s >= config.RELEVANT_THRESHOLD for s in scores)
    if best >= config.CORRECT_THRESHOLD and n_relevant >= config.MIN_RELEVANT_CHUNKS:
        return "CORRECT"
    if best < config.INCORRECT_THRESHOLD:
        return "INCORRECT"
    return "AMBIGUOUS"


def rewrite_query(question: str, tried: list[str]) -> str:
    raw = get_llm(json_mode=True).invoke(
        REWRITE_PROMPT.format(question=question, tried="; ".join(tried))
    ).content
    query = str(parse_json(raw).get("query", "")).strip()
    return query if query and query not in tried else f"{question} university handbook details"


def _tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())  # keeps codes like cs305.3
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in STOPWORDS]


def _split_claims(answer: str) -> list[str]:
    text = _CITATION.sub("", answer)
    claims = []
    for part in re.split(r"(?<=[.!?])\s+|\n+", text):
        part = _LEAD_IN.sub("", _LIST_MARK.sub("", part.strip()))
        if len(_tokens(part)) >= 2:
            claims.append(part.strip())
    return claims


def _lexical_overlap(claim: str, evidence_grams: set) -> float:
    """Share of the claim's word pairs found in the evidence (pairs, so that
    re-combining evidence words into a new fact does not count as support)."""
    toks = _tokens(claim)
    grams = list(zip(toks, toks[1:])) or toks
    return sum(g in evidence_grams for g in grams) / len(grams)


def verify_answer(question: str, answer: str, docs, model: str | None = None) -> dict:
    """Two-stage check per sentence: cheap lexical overlap first, then an LLM yes/no label."""
    claims = _split_claims(answer)
    if not claims:
        return {"support_score": 0.0, "unsupported_claims": [answer], "supported": False, "checks": []}

    ev_tokens = _tokens(" ".join(d.page_content for d in docs))
    evidence_grams = set(ev_tokens) | set(zip(ev_tokens, ev_tokens[1:]))
    context = format_docs(docs)
    checks = []
    for claim in claims:
        overlap = _lexical_overlap(claim, evidence_grams)
        if overlap >= config.LEXICAL_SUPPORT_THRESHOLD:
            checks.append({"claim": claim, "supported": True, "method": "lexical",
                           "overlap": round(overlap, 2), "reason": "stated in the evidence"})
            continue
        raw = get_llm(json_mode=True, model=model).invoke(
            CLAIM_PROMPT.format(context=context, question=question, claim=claim)
        ).content
        data = parse_json(raw)
        label = str(data.get("supported", "no")).strip().lower()
        checks.append({"claim": claim, "supported": label == "yes", "method": "llm",
                       "overlap": round(overlap, 2), "reason": str(data.get("reason", ""))})

    score = sum(c["supported"] for c in checks) / len(checks)
    return {
        "support_score": score,
        "unsupported_claims": [c["claim"] for c in checks if not c["supported"]],
        "supported": score >= config.VERIFY_THRESHOLD,
        "checks": checks,
    }


def _abstain(start, evidence, trace, action, attempts):
    trace["action"] = action
    return {
        "pipeline": "corrective",
        "answer": config.ABSTAIN_MESSAGE,
        "docs": evidence,
        "abstained": True,
        "retries": attempts - 1,
        "latency": time.perf_counter() - start,
        "trace": trace,
    }


def answer_corrective(question: str, max_retries: int = config.MAX_RETRIES) -> dict:
    start = time.perf_counter()
    vs = get_vectorstore()
    trace = {"attempts": [], "verification": None, "action": None}
    grade_cache: dict[str, tuple[float, str]] = {}
    evidence_pool: dict[str, tuple[object, float]] = {}
    tried: list[str] = []
    query = question

    # 1) Retrieve -> grade -> retry loop
    for attempt in range(max_retries + 1):
        k = config.TOP_K + attempt * config.K_STEP
        docs = vs.similarity_search(query, k=k)
        grades = []
        for doc in docs:
            key = _key(doc)
            if key not in grade_cache:
                grade_cache[key] = grade_chunk(question, doc)  # always grade vs ORIGINAL question
            score, reason = grade_cache[key]
            grades.append({
                "source": doc.metadata.get("source"),
                "page": doc.metadata.get("page"),
                "score": round(score, 2),
                "reason": reason,
            })
            if score >= config.RELEVANT_THRESHOLD:
                if key not in evidence_pool or evidence_pool[key][1] < score:
                    evidence_pool[key] = (doc, score)

        verdict = retrieval_verdict([g["score"] for g in grades])
        trace["attempts"].append({"attempt": attempt, "query": query, "k": k,
                                  "verdict": verdict, "grades": grades})
        tried.append(query)
        if verdict == "CORRECT":
            break
        if attempt < max_retries:
            query = rewrite_query(question, tried)

    attempts = len(trace["attempts"])
    evidence = [d for d, _ in sorted(evidence_pool.values(), key=lambda x: -x[1])]
    evidence = evidence[: config.MAX_CONTEXT_CHUNKS]

    # 2) Abstain if no relevant evidence survived grading
    if not evidence:
        return _abstain(start, evidence, trace, "abstain_no_evidence", attempts)

    # 3) Generate from verified evidence only
    context = format_docs(evidence)
    llm = get_llm()
    answer = llm.invoke(GENERATE_PROMPT.format(context=context, question=question)).content.strip()
    if "INSUFFICIENT" in answer.upper()[:40]:
        return _abstain(start, evidence, trace, "abstain_model_insufficient", attempts)

    # 4) Verify the answer against the evidence; regenerate once if needed
    verification = verify_answer(question, answer, evidence)
    trace["verification"] = verification
    action = "answered"
    if not verification["supported"]:
        claims = "\n".join(f"- {c}" for c in verification["unsupported_claims"]) or "- (unspecified)"
        answer = llm.invoke(REGENERATE_PROMPT.format(
            claims=claims, context=context, question=question)).content.strip()
        if "INSUFFICIENT" in answer.upper()[:40]:
            return _abstain(start, evidence, trace, "abstain_after_regeneration", attempts)
        verification = verify_answer(question, answer, evidence)
        trace["verification_after_regen"] = verification
        if not verification["supported"]:
            return _abstain(start, evidence, trace, "abstain_unverified", attempts)
        action = "answered_after_regeneration"

    trace["action"] = action
    return {
        "pipeline": "corrective",
        "answer": answer,
        "docs": evidence,
        "abstained": False,
        "retries": attempts - 1,
        "latency": time.perf_counter() - start,
        "trace": trace,
    }