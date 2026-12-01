"""
Evaluation script - compares retrieval strategies and the extractive reader.

Usage:
    python evaluate.py
    python evaluate.py --pdf samples/attention_is_all_you_need.pdf --questions eval/questions.json

Retrieval metrics (a hit = a retrieved chunk comes from a gold page):
    Hit@k  - fraction of questions with at least one correct chunk in the top k
    MRR    - Mean Reciprocal Rank of the first correct chunk (1.0 = always ranked first)

Reader metric (offline extractive QA, on the hybrid + rerank retrieval):
    Answer match - normalised gold answer contained in the predicted span or vice versa

Results are printed and saved to eval/results.csv for the project report.
"""

import argparse
import csv
import json
import re
import time
import warnings

warnings.filterwarnings("ignore")

from rag.generator import ExtractiveReader
from rag.ingest import ingest_pdf
from rag.retriever import HybridRetriever, load_embedder, load_reranker

CONFIGS = [  # (label, mode, rerank)
    ("BM25 (keyword)", "bm25", False),
    ("Dense (embeddings)", "dense", False),
    ("Hybrid (RRF)", "hybrid", False),
    ("Hybrid + cross-encoder rerank", "hybrid", True),
]
K_VALUES = (1, 3, 5)


def normalise(s: str) -> str:
    """Lowercase, drop punctuation, keep decimal points inside numbers (e.g. 28.4)."""
    tokens = re.sub(r"[^a-z0-9.]+", " ", s.lower()).split()
    return " ".join(t.strip(".") for t in tokens if t.strip("."))


def answer_matches(pred: str, gold: str) -> bool:
    p, g = normalise(pred), normalise(gold)
    return bool(p) and (g in p or p in g)


def token_f1(pred: str, gold: str) -> float:
    """SQuAD-style token-overlap F1 - gives partial credit (e.g. '8 P100 GPUs'
    vs '8 NVIDIA P100 GPUs' scores 0.86 instead of 0)."""
    p, g = normalise(pred).split(), normalise(gold).split()
    common = sum(min(p.count(t), g.count(t)) for t in set(p))
    if not p or not g or common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default="samples/attention_is_all_you_need.pdf")
    ap.add_argument("--questions", default="eval/questions.json")
    ap.add_argument("--out", default="eval/results.csv")
    args = ap.parse_args()

    questions = json.load(open(args.questions, encoding="utf-8"))
    chunks = ingest_pdf(args.pdf, args.pdf)
    print(f"Indexed {len(chunks)} chunks; evaluating {len(questions)} questions.\n")

    retriever = HybridRetriever(load_embedder(), load_reranker())
    retriever.index(chunks)

    rows = []
    for label, mode, rerank in CONFIGS:
        hits = {k: 0 for k in K_VALUES}
        rr_sum = 0.0
        t0 = time.perf_counter()
        for q in questions:
            results = retriever.search(q["question"], k=max(K_VALUES), mode=mode, rerank=rerank)
            pages = [c.page for c, _ in results]
            first = next((i for i, p in enumerate(pages) if p in q["pages"]), None)
            if first is not None:
                rr_sum += 1.0 / (first + 1)
                for k in K_VALUES:
                    hits[k] += first < k
        ms = (time.perf_counter() - t0) * 1000 / len(questions)
        n = len(questions)
        row = {"method": label, **{f"Hit@{k}": round(hits[k] / n, 3) for k in K_VALUES},
               "MRR": round(rr_sum / n, 3), "ms/query": round(ms, 1)}
        rows.append(row)

    # ---- print retrieval table ----
    headers = list(rows[0].keys())
    widths = [max(len(h), *(len(str(r[h])) for r in rows)) for h in headers]
    line = " | ".join(h.ljust(w) for h, w in zip(headers, widths))
    print("RETRIEVAL\n" + line + "\n" + "-" * len(line))
    for r in rows:
        print(" | ".join(str(r[h]).ljust(w) for h, w in zip(headers, widths)))

    # ---- extractive reader on the best retrieval setting ----
    reader = ExtractiveReader()
    correct, f1_sum, details = 0, 0.0, []
    for q in questions:
        results = retriever.search(q["question"], k=5, mode="hybrid", rerank=True)
        ans = reader.answer(q["question"], results)
        found = bool(ans.confidence)
        pred = ans.text if found else ""
        ok = found and answer_matches(pred, q["answer"])
        f1 = token_f1(pred, q["answer"])
        correct += ok
        f1_sum += f1
        details.append((q["question"], q["answer"], pred or "(no answer)", ok, f1))

    n = len(questions)
    print(f"\nEXTRACTIVE READER (hybrid + rerank, top-5): "
          f"answer match {correct}/{n} = {correct / n:.0%} | mean token-F1 = {f1_sum / n:.2f}\n")
    for question, gold, pred, ok, f1 in details:
        print(f"  [{'OK' if ok else '--'}] F1={f1:.2f} {question}\n"
              f"        gold: {gold} | pred: {pred[:70]}")

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=headers + ["reader_answer_match", "reader_f1"])
        w.writeheader()
        for r in rows:
            is_best = r["method"].endswith("rerank")
            r["reader_answer_match"] = round(correct / n, 3) if is_best else ""
            r["reader_f1"] = round(f1_sum / n, 3) if is_best else ""
            w.writerow(r)
    print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
