import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from crag import config
from crag.baseline import answer_baseline
from crag.core import get_llm, parse_json
from crag.corrective import answer_corrective, verify_answer

PIPELINES = {"baseline": answer_baseline, "corrective": answer_corrective}

JUDGE_PROMPT = """Compare a system answer with the reference answer for a university question.

Question: {question}
Reference answer: {reference}
System answer: {answer}

Score: 1 = correct and complete, 0.5 = partially correct, 0 = wrong or missing key facts.
Return JSON only: {{"score": <0, 0.5 or 1>, "reason": "<short reason>"}}"""


def load_dataset(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip() and not line.startswith("//")]


def judge_correctness(question, reference, answer):
    raw = get_llm(json_mode=True, model=config.JUDGE_MODEL).invoke(
        JUDGE_PROMPT.format(question=question, reference=reference, answer=answer)
    ).content
    try:
        return float(parse_json(raw).get("score", 0))
    except (TypeError, ValueError):
        return 0.0


def evaluate(dataset, limit=None):
    rows = []
    items = dataset[:limit] if limit else dataset
    for n, item in enumerate(items, 1):
        q = item["question"]
        for name, fn in PIPELINES.items():
            print(f"[RUN {n}/{len(items)}] {name:<10} {q[:70]}")
            res = fn(q)
            sources = sorted({d.metadata.get("source") for d in res["docs"]})
            row = {
                "id": item["id"], "pipeline": name, "question": q,
                "answerable": item["answerable"], "abstained": res["abstained"],
                "answer": res["answer"], "latency": round(res["latency"], 2),
                "retries": res["retries"], "action": res["trace"].get("action"),
                "sources": "; ".join(s for s in sources if s),
                "correctness": None, "support_score": None, "unsupported": None,
                "source_hit": None,
            }
            if not res["abstained"]:
                # Groundedness: is the answer supported by what was retrieved?
                v = verify_answer(q, res["answer"], res["docs"], model=config.JUDGE_MODEL)
                row["support_score"] = v["support_score"]
                row["unsupported"] = not v["supported"]
            if item["answerable"]:
                row["correctness"] = 0.0 if res["abstained"] else judge_correctness(
                    q, item["reference_answer"], res["answer"])
                if item.get("source_doc"):
                    row["source_hit"] = item["source_doc"] in sources
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(df):
    out = []
    for name, g in df.groupby("pipeline"):
        ans, unans = g[g.answerable], g[~g.answerable]
        answered, abstained = g[~g.abstained], g[g.abstained]
        correct_abst = (abstained.answerable == False).sum()
        out.append({
            "pipeline": name,
            "n_questions": len(g),
            "answer_accuracy": ans.correctness.mean(),
            "unsupported_answer_rate": answered.unsupported.astype(float).mean() if len(answered) else 0,
            "hallucination_rate_unanswerable": (~unans.abstained).mean() if len(unans) else 0,
            "abstention_precision": correct_abst / len(abstained) if len(abstained) else 0,
            "abstention_recall": correct_abst / len(unans) if len(unans) else 0,
            "false_abstention_rate": ans.abstained.mean() if len(ans) else 0,
            "abstention_accuracy": (g.abstained == ~g.answerable).mean(),
            "source_hit_rate": ans.source_hit.dropna().astype(float).mean(),
            "avg_latency_s": g.latency.mean(),
            "p95_latency_s": g.latency.quantile(0.95),
            "avg_retries": g.retries.mean(),
        })
    return pd.DataFrame(out).round(3)


def plot(summary, out_dir):
    metrics = ["answer_accuracy", "unsupported_answer_rate", "hallucination_rate_unanswerable",
               "abstention_precision", "abstention_recall", "false_abstention_rate"]
    s = summary.set_index("pipeline")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [3, 1]})
    s[metrics].T.plot(kind="bar", ax=axes[0], rot=30)
    axes[0].set_title("Quality metrics (higher accuracy/precision/recall is better)")
    axes[0].set_ylim(0, 1)
    s[["avg_latency_s"]].plot(kind="bar", ax=axes[1], rot=0, legend=False)
    axes[1].set_title("Average latency (s)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "comparison.png"), dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="evaluation/dataset.jsonl")
    parser.add_argument("--limit", type=int, default=None, help="run only the first N questions")
    args = parser.parse_args()

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    df = evaluate(load_dataset(args.dataset), args.limit)
    df.to_csv(os.path.join(config.RESULTS_DIR, "per_question.csv"), index=False)
    summary = summarize(df)
    summary.to_csv(os.path.join(config.RESULTS_DIR, "summary.csv"), index=False)
    plot(summary, config.RESULTS_DIR)
    print("\n", summary.T.to_string())
    print(f"\n[OK] Saved results to '{config.RESULTS_DIR}/'")