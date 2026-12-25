import json
from pathlib import Path

import pytest

from dispute_assistant import answer as A
from dispute_assistant.chunking import MAX_WORDS, load_chunks
from dispute_assistant.retrieval import tokenize
from eval.run import gold_rank, load_questions, score_answer

CHUNKS = load_chunks()
BY_LABEL = {label: c for c in CHUNKS for label in c.labels}


def reply(**kw):
    return json.dumps(kw)


def test_chunks_are_short_unique_and_cited():
    assert len({c.id for c in CHUNKS}) == len(CHUNKS)
    assert all(0 < len(c.text.split()) <= MAX_WORDS and c.cite and c.url for c in CHUNKS)


def test_no_policy_text_is_lost():
    kept = " ".join(" ".join(c.text for c in CHUNKS).split())

    def walk(node):
        for sentence in node["text"].split(". "):
            assert " ".join(sentence.split()) in kept, node["label"]
        for child in node["children"]:
            walk(child)

    for path in (Path(__file__).parent.parent / "data" / "policies").glob("*.json"):
        for node in json.loads(path.read_text(encoding="utf-8"))["nodes"]:
            walk(node)


def test_question_set_shape_and_gold_labels_exist():
    qs = load_questions()
    kinds = [q["type"] for q in qs]
    assert [kinds.count(t) for t in ("normal", "tricky", "uncovered")] == [20, 5, 5]
    assert all(label in BY_LABEL for q in qs for label in q["gold"])


def test_expected_answers_pass_their_own_check():
    for q in load_questions():
        result = A.Answer(q["answer"] or A.REFUSAL, refused=q["answer"] is None)
        assert score_answer(q, result), q["id"]


def test_tokenize_keeps_amounts_and_stems():
    assert tokenize("The $50 was refunded") == ["$50", "refund"]


def test_gold_rank():
    target = BY_LABEL["1005-6-b-1"]
    other = BY_LABEL["1026-13-c-1"]
    assert gold_rank([other, target], ["1005-6-b-1"]) == 2
    assert gold_rank([other], ["1005-6-b-1"]) is None


def test_good_reply_is_answered_with_citations():
    r = A.answer("q", CHUNKS[:3], lambda *_: "```json\n" + reply(answerable=True, answer="Yes.", citations=[2, 2]) + "\n```")
    assert not r.refused and r.text == "Yes." and r.citations == [CHUNKS[1]]


@pytest.mark.parametrize("raw", [
    "",
    "The limit is $50.",
    "{not json}",
    reply(answerable=False, answer="$50", citations=[1]),
    reply(answerable="false", answer="$50", citations=[1]),
    reply(answerable=True, answer="$50", citations=[]),
    reply(answerable=True, answer="$50", citations=[9]),
    reply(answerable=True, answer="", citations=[1]),
    reply(answerable=True, answer="$50"),
])
def test_anything_uncited_or_malformed_is_refused(raw):
    r = A.answer("q", CHUNKS[:3], lambda *_: raw)
    assert r.refused and r.text == A.REFUSAL and not r.citations


def test_no_sections_means_refusal_without_calling_the_llm():
    assert A.answer("q", [], lambda *_: pytest.fail("LLM was called")).refused
