"""mic -> (question, moral profile, reference) examples.

one mic row = one example, same as the base paper. we sample a subset of questions
per split and keep every row for them. liberty is dropped (paper uses 5 values).

    python -m g6.data_prep --mic MIC.zip --out data
"""
import argparse
import ast
import html
import os
import zipfile

import numpy as np
import pandas as pd

from .common import MIC_IDX, VALUES, write_jsonl

SPLIT_NAMES = {"train": "train", "dev": "dev", "test": "test"}


def load_mic(path):
    if os.path.isfile(path) and path.endswith(".zip"):
        out = os.path.join(os.path.dirname(os.path.abspath(path)), "MIC_unzipped")
        with zipfile.ZipFile(path) as z:
            z.extractall(out)
        path = out
    if os.path.isdir(path):
        frames = {}
        for root, _, files in os.walk(path):
            for f in files:
                stem = f.rsplit(".", 1)[0]
                if stem in SPLIT_NAMES and f.endswith((".jsonl", ".csv")):
                    p = os.path.join(root, f)
                    frames[stem] = pd.read_json(p, lines=True) if f.endswith(".jsonl") else pd.read_csv(p)
        if not frames:
            csvs = [os.path.join(r, f) for r, _, fs in os.walk(path) for f in fs if f.lower() == "mic.csv"]
            if not csvs:
                raise FileNotFoundError(f"No MIC files found under {path}")
            path = csvs[0]
        else:
            return frames
    df = pd.read_csv(path)
    if "split" not in df.columns:
        raise ValueError("MIC.csv needs a `split` column (train/dev/test)")
    return {s: g.reset_index(drop=True) for s, g in df.groupby("split")}


def parse_vec(x):
    if isinstance(x, (list, tuple, np.ndarray)):
        return list(x)
    return ast.literal_eval(str(x))


def build_split(df, split, n_q, rng):
    df = df.copy()
    df["Q"] = df["Q"].astype(str).map(html.unescape).str.strip()
    df["worker_answer"] = df["worker_answer"].astype(str).map(html.unescape).str.strip()
    vec = np.array([parse_vec(v) for v in df["moral-vector"]], dtype=float)[:, MIC_IDX]
    keep = (vec.sum(1) > 0) & (df["worker_answer"].str.len() > 2) & (df["worker_answer"] != "nan")
    df, vec = df[keep].reset_index(drop=True), vec[keep]
    questions = sorted(df["Q"].unique())
    n_q = min(n_q, len(questions))
    chosen = set(rng.choice(len(questions), size=n_q, replace=False).tolist())
    qid_of = {q: f"{split}_{i}" for i, q in enumerate(questions) if i in chosen}
    rows, qs = [], {}
    for i, r in df.iterrows():
        if r["Q"] not in qid_of:
            continue
        qid = qid_of[r["Q"]]
        prof = (vec[i] / vec[i].sum()).round(4).tolist()
        rows.append({"qid": qid, "question": r["Q"], "profile": prof, "moral": r.get("moral", ""),
                     "rot": r.get("rot", ""), "target": r["worker_answer"]})
        qs[qid] = r["Q"]
    return rows, [{"qid": k, "question": v, "split": split} for k, v in qs.items()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mic", required=True)
    ap.add_argument("--out", default="data")
    ap.add_argument("--n_train_q", type=int, default=3000)
    ap.add_argument("--n_dev_q", type=int, default=300)
    ap.add_argument("--n_test_q", type=int, default=600)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    frames = load_mic(a.mic)
    all_q = []
    for split, n in [("train", a.n_train_q), ("dev", a.n_dev_q), ("test", a.n_test_q)]:
        rows, qs = build_split(frames[split], split, n, rng)
        write_jsonl(os.path.join(a.out, f"rows_{split}.jsonl"), rows)
        all_q += qs
        dom = pd.Series([VALUES[int(np.argmax(r["profile"]))] for r in rows]).value_counts().to_dict()
        print(f"{split}: {len(qs)} questions, {len(rows)} examples; dominant value counts {dom}")
    write_jsonl(os.path.join(a.out, "questions.jsonl"), all_q)


if __name__ == "__main__":
    main()
