"""Step 1: collect and clean the policy text.

Reads the CFPB's official regulation XML (github.com/cfpb/regulations-xml, public
domain) and writes one small JSON file per policy section to data/policies/.
The output is committed, so you only need to run this to rebuild it:

    python scripts/collect.py                       # downloads the XML
    python scripts/collect.py --source path/to/regulations-xml   # uses a local clone
"""
import argparse
import json
import re
import urllib.request
from pathlib import Path

from lxml import etree

COMMIT = "f00f32f40fed9ad7848ff63da483af876a70095e"
RAW = f"https://raw.githubusercontent.com/cfpb/regulations-xml/{COMMIT}/"
OUT = Path(__file__).resolve().parent.parent / "data" / "policies"
NS = {"r": "eregs"}
FILES = {
    "1005": "regulation/1005/2018-01305.xml",  # Regulation E: debit cards, transfers, prepaid
    "1026": "regulation/1026/2018-01305.xml",  # Regulation Z: credit cards
}
SECTIONS = {
    "1005": ["2", "6", "10", "11", "18", "33", "34"],
    "1026": ["11", "12", "13"],
}
NAMES = {"1005": "Regulation E", "1026": "Regulation Z"}


def clean(el):
    if el is None:
        return ""
    el = etree.fromstring(etree.tostring(el, with_tail=False))
    for junk in el.iter("{eregs}footnote", "{eregs}graphic", "{eregs}callout"):
        junk.clear(keep_tail=True)
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()


def cite(label):
    """1005-11-c-2-ii -> § 1005.11(c)(2)(ii); 1005-11-c-Interp-1-i -> Comment 11(c)-1.i"""
    part, section, *rest = label.split("-")
    if "Interp" in rest:
        i = rest.index("Interp")
        where = section + "".join(f"({p})" for p in rest[:i])
        number = ".".join(rest[i + 1:])
        return f"{NAMES[part]} Comment {where}" + (f"-{number}" if number else "")
    return f"§ {part}.{section}" + "".join(f"({p})" for p in rest)


def node(el, tag):
    return {
        "label": el.get("label"),
        "cite": cite(el.get("label")),
        "title": clean(el.find("r:title", NS)),
        "text": clean(el.find("r:content", NS)),
        "children": [node(c, tag) for c in el.findall(f"r:{tag}", NS)],
    }


def load_xml(path, source):
    if source:
        return etree.parse(str(Path(source) / path)).getroot()
    with urllib.request.urlopen(RAW + path, timeout=120) as r:
        return etree.fromstring(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", help="path to a local clone of cfpb/regulations-xml")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for part, path in FILES.items():
        root = load_xml(path, args.source)
        rules = {s.get("label"): s for s in root.iterfind(".//r:section", NS)}
        comments = {s.get("label"): s for s in root.iterfind(".//r:interpSection", NS)}
        for num in SECTIONS[part]:
            rule = rules[f"{part}-{num}"]
            comment = comments.get(f"{part}-{num}-Interp")
            nodes = [node(p, "paragraph") for p in rule.findall("r:paragraph", NS)]
            if comment is not None:
                nodes += [node(p, "interpParagraph") for p in comment.findall("r:interpParagraph", NS)]
            subject = clean(rule.find("r:subject", NS)).split(" ", 2)[2].rstrip(".")
            doc = {
                "id": f"{part}-{num}",
                "title": f"{NAMES[part]} § {part}.{num}: {subject}",
                "url": f"https://www.consumerfinance.gov/rules-policy/regulations/{part}/{num}/",
                "source": RAW + path,
                "nodes": nodes,
            }
            (OUT / f"{doc['id']}.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"{doc['id']}: {doc['title']}")


if __name__ == "__main__":
    main()
