"""QASPER v0.3 development split. One paragraph per logical page."""

import hashlib
import json
import random
import tarfile
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

URL = "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz"
SHA = "a28fdf966db827bcee3d873107d6b6669864fb7ca8fbf73a192f5e39191bdb5a"
ROOT = Path("data")
SEED = 1729


@dataclass(frozen=True)
class Case:
    id: str
    query: str
    gold: set[int]
    answers: list[str]


@dataclass(frozen=True)
class Paper:
    id: str
    pages: list[str]
    cases: list[Case]
    total: int


def normalize(text):
    return " ".join(text.split())


def prepare(key, paper):
    pages = [p for sec in paper["full_text"] for p in sec["paragraphs"]]
    cases = []
    for qa in paper["qas"]:
        answers = []
        evidence = set()
        for ann in qa["answers"]:
            a = ann["answer"]
            if a["unanswerable"]:
                continue
            answer = a["free_form_answer"] or ", ".join(a["extractive_spans"])
            if a["yes_no"] is not None:
                answer = "yes" if a["yes_no"] else "no"
            if answer:
                answers.append(answer)
                evidence.update(normalize(e) for e in a["evidence"] if e.strip())
        gold = {i for i, p in enumerate(pages, 1) if normalize(p) in evidence}
        if gold:
            cases.append(Case(qa["question_id"], qa["question"], gold, answers))
    return Paper(key, pages, cases, len(paper["qas"]))


def load(count=48):
    ROOT.mkdir(exist_ok=True)
    path = ROOT / "qasper.tgz"
    if not path.exists():
        with urlopen(URL, timeout=90) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != SHA:
            raise ValueError("Unexpected QASPER download")
        path.write_bytes(data)
    else:
        if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
            raise ValueError("QASPER checksum mismatch")
    with tarfile.open(path) as f:
        member = f.extractfile("qasper-dev-v0.3.json")
        if member is None:
            raise ValueError("Missing qasper-dev-v0.3.json in archive")
        raw = json.load(member)
    ids = sorted(raw)
    random.Random(SEED).shuffle(ids)
    return [prepare(k, raw[k]) for k in ids[:count]]
