"""examples + collators for the flat and hierarchical models"""
import os

import torch

from .common import VALUES, profile_text, read_jsonl, split_sentences


def load_examples(data_dir, split, limit=None):
    agents = {r["qid"]: r["answers"] for r in read_jsonl(os.path.join(data_dir, "agents.jsonl"))}
    rows = read_jsonl(os.path.join(data_dir, f"rows_{split}.jsonl"))
    ex = []
    for r in rows:
        if r["qid"] in agents:
            r = dict(r)
            r["answers"] = [agents[r["qid"]][v] for v in VALUES]
            ex.append(r)
    if limit:
        ex = ex[:limit]
    return ex


def _labels(tok, targets, max_tgt):
    t = tok(targets, max_length=max_tgt, truncation=True, padding=True, return_tensors="pt").input_ids
    t[t == tok.pad_token_id] = -100
    return t


class FlatCollator:
    """paper style: everything in one sequence"""

    def __init__(self, tok, max_src=512, max_tgt=64):
        self.tok, self.max_src, self.max_tgt = tok, max_src, max_tgt

    def source(self, e):
        ans = " ".join(f"{v}: {a}" for v, a in zip(VALUES, e["answers"]))
        return f"question: {e['question']} profile: {profile_text(e['profile'])} answers: {ans}"

    def __call__(self, batch):
        enc = self.tok([self.source(e) for e in batch], max_length=self.max_src, truncation=True,
                       padding=True, return_tensors="pt")
        return {
            "input_ids": enc.input_ids,
            "attention_mask": enc.attention_mask,
            "profile": torch.tensor([e["profile"] for e in batch], dtype=torch.float),
            "labels": _labels(self.tok, [e["target"] for e in batch], self.max_tgt),
        }


class HierCollator:
    """one passage per agent, plus a sentence id per token (0 prefix, 1..S sentences, -1 pad)"""

    def __init__(self, tok, max_passage=128, max_q=64, max_tgt=64, max_sents=6):
        self.tok, self.L, self.max_q, self.max_tgt, self.S = tok, max_passage, max_q, max_tgt, max_sents

    def passage(self, e, k):
        tok = self.tok
        q_ids = tok(f"question: {e['question']}", add_special_tokens=False).input_ids
        rest = tok(f"profile: {profile_text(e['profile'])} agent: {VALUES[k]} answer:",
                   add_special_tokens=False).input_ids
        a_ids, a_seg = [], []
        for j, s in enumerate(split_sentences(e["answers"][k], self.S)):
            sid = tok(s, add_special_tokens=False).input_ids
            a_ids += sid
            a_seg += [j + 1] * len(sid)
        budget = self.L - 1
        over = len(q_ids) + len(rest) + len(a_ids) - budget
        if over > 0:  # cut the question first, keep 16 tokens
            q_ids = q_ids[: max(16, len(q_ids) - over)]
        a_room = budget - len(q_ids) - len(rest)
        a_ids, a_seg = a_ids[:a_room], a_seg[:a_room]
        ids = q_ids + rest + a_ids
        seg = [0] * (len(q_ids) + len(rest)) + a_seg
        ids.append(tok.eos_token_id)
        seg.append(0)
        return ids, seg

    def __call__(self, batch):
        B, K, L = len(batch), len(VALUES), self.L
        input_ids = torch.full((B, K, L), self.tok.pad_token_id, dtype=torch.long)
        attn = torch.zeros((B, K, L), dtype=torch.long)
        seg = torch.full((B, K, L), -1, dtype=torch.long)
        for b, e in enumerate(batch):
            for k in range(K):
                ids, sg = self.passage(e, k)
                n = len(ids)
                input_ids[b, k, :n] = torch.tensor(ids)
                attn[b, k, :n] = 1
                seg[b, k, :n] = torch.tensor(sg)
        # drop shared padding
        used = int(attn.sum(-1).max())
        input_ids, attn, seg = (x[..., :used].contiguous() for x in (input_ids, attn, seg))
        q = self.tok([f"question: {e['question']}" for e in batch], max_length=self.max_q, truncation=True,
                     padding=True, return_tensors="pt")
        return {
            "input_ids": input_ids, "attention_mask": attn, "seg": seg,
            "q_ids": q.input_ids, "q_mask": q.attention_mask,
            "profile": torch.tensor([e["profile"] for e in batch], dtype=torch.float),
            "labels": _labels(self.tok, [e["target"] for e in batch], self.max_tgt),
        }
