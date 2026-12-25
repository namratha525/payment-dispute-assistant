# Payment dispute assistant

Ask a question about a refund, a stolen card or a billing error. The assistant answers only from the actual rules, shows the section it used, and says "I don't know" when the rules don't cover it.

![The app in search-only mode](docs/screenshot.png)

## Which search method won?

The test set has 30 questions: 20 normal, 5 tricky, and 5 the policies don't cover. For the 25 that have an answer, this is how often each search method found a section containing it:

| Search method | In top 5 | Ranked first | MRR@10 |
|---|---|---|---|
| Keyword (BM25) | 11/25 (44%) | 5/25 | 0.301 |
| **Embeddings (MiniLM)** | **19/25 (76%)** | **10/25** | **0.533** |
| Hybrid (both, rank fusion) | 18/25 (72%) | 10/25 | 0.522 |

**Embeddings won, and hybrid did not beat them.** People ask about "my bank" and "a stolen card"; the rules say "financial institution" and "access device". Keyword search misses those matches, and mixing its results in pushed some good sections down. With 25 questions, the one-question gap between embeddings and hybrid is too small to be conclusive. The gap to keyword search is much larger.

**LLM answers have not been scored yet.** Run `python -m eval.run --answers` with your own key to measure accuracy and refusals.

### How the test was kept fair

- The questions, answers and correct paragraphs were written from the policy text before any search was run, and weren't changed afterwards.
- The first test run used keyword search without word stemming: keyword 9/25, embeddings 19/25, hybrid 15/25. Stemming was then chosen on 15 separate [development questions](eval/dev_questions.json) and the test was run again. Those later numbers are in the table.
- The development questions are harder: every method found 6 of 15 in the top 5.

### Where it still fails

Embeddings missed 6 of the 25: N03, N07, N14, N16, N18 and T02 in [questions.json](eval/questions.json). Most need a link between everyday words and legal ones, such as "sending money abroad" and "remittance transfer". Good next steps are a reranker, or having the LLM rewrite the question in the policy's wording before searching.

## How it works

1. **Collect:** `scripts/collect.py` extracts 10 sections of US payment rules and cleans them.
2. **Split:** 675 sections of up to 150 words, each keeping its citation, headings and link.
3. **Store:** `all-MiniLM-L6-v2` embeddings saved in Chroma.
4. **Retrieve:** the 5 closest sections, by embeddings, keyword or hybrid search.
5. **Answer:** the LLM sees only those sections and must cite them.
6. **Refuse:** it refuses if the sections don't hold the answer. The code also turns any reply with missing or invalid citations into a refusal.

## The policies

| Rule | Covers | Sections used |
|---|---|---|
| Regulation E (12 CFR 1005) | Debit cards, bank transfers, prepaid cards, sending money abroad | 1005.2, .6, .10, .11, .18, .33, .34 |
| Regulation Z (12 CFR 1026) | Credit cards | 1026.11, .12, .13 |

The text comes from the Consumer Financial Protection Bureau's [public repository](https://github.com/cfpb/regulations-xml). It is a 2018 snapshot of the version taking effect in April 2019, so check the linked page for current wording. These are US rules. This is general information, not legal advice.

## Run it

Needs Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m streamlit run app.py
```

The first run downloads the embedding model (about 90 MB). Without an API key the app works in search-only mode. For written answers, copy `.env.example` to `.env` and add a key and model name from any provider with an OpenAI-compatible API.

```bash
python -m pytest                 # unit tests
python -m eval.run               # compare search methods, no key needed
python -m eval.run --dev         # same, on the development questions
python -m eval.run --answers     # score the LLM's answers and refusals
```

`--answers` saves every reply to `eval/results/answers.csv`. The automatic check only looks for key facts such as "$50" or "10 business days", so read the replies before quoting a score. If your provider limits requests, add `--pause 5`.

## Files

```
app.py                      Streamlit page
dispute_assistant/          splitting, search, answers
scripts/collect.py          rebuilds data/policies from the official source
data/policies/              cleaned policy text
eval/                       questions, scoring, results
tests/                      unit tests
```
