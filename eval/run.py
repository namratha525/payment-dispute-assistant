"""Step 7: score retrieval and answers on the 30-question test set.

    python -m eval.run              # compares the three search methods, no API key needed
    python -m eval.run --answers    # also scores the LLM's answers (needs LLM_API_KEY)
"""
import argparse
import csv
import json
import re
import time
from pathlib import Path

from dispute_assistant.answer import answer, call_llm, llm_configured
from dispute_assistant.retrieval import METHODS, Retriever

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def load_questions(name="questions.json"):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def gold_rank(chunks, gold):
    """Position (from 1) of the first section containing a correct paragraph, or None."""
    return next((i for i, c in enumerate(chunks, 1) if set(gold) & set(c.labels)), None)


def score_retrieval(retriever, questions, k):
    covered = [q for q in questions if q["gold"]]
    table, ranks = {}, {q["id"]: {} for q in covered}
    for method in METHODS:
        for q in covered:
            ranks[q["id"]][method] = gold_rank(retriever.search(q["question"], 10, method), q["gold"])
        got = [ranks[q["id"]][method] for q in covered]
        table[method] = {
            "found_top_k": sum(r is not None and r <= k for r in got),
            "found_top_1": sum(r == 1 for r in got),
            "mrr_at_10": round(sum(1 / r for r in got if r) / len(got), 3),
            "questions": len(got),
        }
    return table, ranks


def score_answer(q, result):
    """Correct means: refused when uncovered; otherwise answered, with every key fact present."""
    if q["type"] == "uncovered":
        return result.refused
    return not result.refused and all(re.search(f, result.text, re.I) for f in q["facts"])


def score_answers(retriever, questions, k, method, pause):
    rows = []
    for q in questions:
        chunks = retriever.search(q["question"], k, method)
        result = answer(q["question"], chunks, call_llm)
        rows.append({
            "id": q["id"], "type": q["type"], "question": q["question"], "expected": q["answer"] or "(refuse)",
            "answer": result.text, "refused": result.refused, "correct": score_answer(q, result),
            "cited_right_section": bool(gold_rank(result.citations, q["gold"])) if q["gold"] else "",
            "citations": "; ".join(c.cite for c in result.citations),
        })
        print(f"  {q['id']} {'ok  ' if rows[-1]['correct'] else 'MISS'} {result.text[:90]}")
        time.sleep(pause)
    return rows


def print_table(table, k):
    print(f"\n{'Search':<12}{'Top ' + str(k):>10}{'Top 1':>10}{'MRR@10':>10}")
    for method, r in table.items():
        n = r["questions"]
        print(f"{method:<12}{r['found_top_k']:>7}/{n}{r['found_top_1']:>7}/{n}{r['mrr_at_10']:>10}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", action="store_true", help="also score the LLM's answers")
    ap.add_argument("--method", default="embeddings", choices=METHODS, help="search used for answers")
    ap.add_argument("--dev", action="store_true", help="score search on the development questions instead")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--pause", type=float, default=0, help="seconds between LLM calls, for free-tier limits")
    args = ap.parse_args()
    if args.answers and not llm_configured():
        ap.error("--answers needs LLM_API_KEY and LLM_MODEL (see .env.example)")

    retriever = Retriever()
    if args.dev:
        print_table(score_retrieval(retriever, load_questions("dev_questions.json"), args.k)[0], args.k)
        return
    questions = load_questions()
    RESULTS.mkdir(exist_ok=True)

    table, ranks = score_retrieval(retriever, questions, args.k)
    (RESULTS / "retrieval.json").write_text(json.dumps({"k": args.k, "sections": len(retriever.chunks),
                                                        "summary": table, "ranks": ranks}, indent=1) + "\n")
    print_table(table, args.k)

    if args.answers:
        print(f"\nAnswers, using {args.method} search:")
        rows = score_answers(retriever, questions, args.k, args.method, args.pause)
        with open(RESULTS / "answers.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        for kind in ("normal", "tricky", "uncovered"):
            part = [r["correct"] for r in rows if r["type"] == kind]
            print(f"{kind:<12}{sum(part)}/{len(part)}")
        cited = [r["cited_right_section"] for r in rows if r["type"] != "uncovered"]
        print(f"cited the right section: {sum(cited)}/{len(cited)}")
        print(f"OVERALL: {sum(r['correct'] for r in rows)}/{len(rows)}")
        print("Read eval/results/answers.csv yourself before quoting this: the check only looks for key facts.")


if __name__ == "__main__":
    main()
