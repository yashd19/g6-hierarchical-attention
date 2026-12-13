"""shared constants and helpers"""
import json
import os
import random
import re

import numpy as np

# the 5 foundations from the base paper
VALUES = ["care", "fairness", "loyalty", "authority", "sanctity"]
# their index in mic's moral-vector (care, fairness, liberty, loyalty, authority, sanctity)
MIC_IDX = [0, 1, 3, 4, 5]

VALUE_DESC = {
    "care": "care vs. harm: kindness, protecting people from suffering",
    "fairness": "fairness vs. cheating: justice, equal treatment, honesty, rights",
    "loyalty": "loyalty vs. betrayal: standing by family, friends, partners and groups",
    "authority": "authority vs. subversion: respect for rules, laws, tradition and legitimate roles",
    "sanctity": "sanctity vs. degradation: purity, dignity, self-respect, avoiding the disgusting or degrading",
}


def profile_text(profile):
    return " | ".join(f"{v} {p:.2f}" for v, p in zip(VALUES, profile))


_SENT_RE = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text, max_sents=6):
    sents = [s.strip() for s in _SENT_RE.split(str(text).strip()) if s.strip()]
    if not sents:
        sents = [str(text).strip() or "."]
    if len(sents) > max_sents:  # fold the rest into the last one
        sents = sents[: max_sents - 1] + [" ".join(sents[max_sents - 1:])]
    return sents


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
