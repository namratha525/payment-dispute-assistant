"""Step 2a: split each policy into short sections that keep their citation and link."""
import json
import re
from dataclasses import dataclass
from pathlib import Path

POLICY_DIR = Path(__file__).resolve().parent.parent / "data" / "policies"
MAX_WORDS = 150  # MiniLM reads at most 256 tokens; legal text runs ~1.4 tokens per word


@dataclass
class Chunk:
    id: str
    cite: str
    title: str
    url: str
    text: str
    labels: list  # every paragraph label this chunk contains, used to score retrieval

    @property
    def search_text(self):
        """What gets indexed: the heading gives short paragraphs their context."""
        return f"{self.title}\n{self.text}"


def _words(text):
    return len(text.split())


def _own(node):
    title = node["title"].rstrip(".")
    return f"{title}. {node['text']}".strip() if title else node["text"]


def _split_long(text):
    """Break one oversized paragraph at sentence ends."""
    parts, buf = [], ""
    for sentence in re.split(r"(?<=[.;:])\s+", text):
        if buf and _words(buf) + _words(sentence) > MAX_WORDS:
            parts.append(buf)
            buf = sentence
        else:
            buf = f"{buf} {sentence}".strip()
    return parts + [buf]


def _flatten(node):
    text, labels = _own(node), [node["label"]]
    for child in node["children"]:
        t, l = _flatten(child)
        text, labels = f"{text}\n{t}".strip(), labels + l
    return text, labels


def _pieces(node, trail):
    """Yield (cite, heading trail, text, labels), packing small siblings together."""
    text, labels = _flatten(node)
    here = trail + [node["title"].rstrip(".")] if node["title"] else trail
    if _words(text) <= MAX_WORDS:
        yield node["cite"], trail, text, labels
        return
    parts = _split_long(_own(node))
    for part in parts[:-1]:
        yield node["cite"], trail, part, [node["label"]]
    cite, last, buf, buf_labels = node["cite"], None, parts[-1], [node["label"]]

    def span():
        return f"{cite} to {last}" if last else cite

    for child in node["children"]:
        t, l = _flatten(child)
        if _words(buf) + _words(t) <= MAX_WORDS:
            if not buf:
                cite = child["cite"]
            elif cite != node["cite"]:
                last = child["cite"]
            buf, buf_labels = f"{buf}\n{t}".strip(), buf_labels + l
            continue
        if buf:
            yield span(), here, buf, buf_labels
        if _words(t) > MAX_WORDS:
            yield from _pieces(child, here)
            cite, last, buf, buf_labels = child["cite"], None, "", []
        else:
            cite, last, buf, buf_labels = child["cite"], None, t, l
    if buf:
        yield span(), here, buf, buf_labels


def load_chunks(policy_dir=POLICY_DIR):
    chunks = []
    for path in sorted(Path(policy_dir).glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        for top in doc["nodes"]:
            for cite, trail, text, labels in _pieces(top, []):
                chunks.append(Chunk(
                    id=f"{doc['id']}#{len(chunks):04d}",
                    cite=cite,
                    title=" > ".join([doc["title"]] + trail),
                    url=doc["url"],
                    text=text,
                    labels=labels,
                ))
    return chunks
