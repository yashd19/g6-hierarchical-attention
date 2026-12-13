"""train one variant, keep the best dev checkpoint, predict on test.

    python -m g6.train --variant han --data data --out results
variants: flat, fid, han, han_noprof, han_nosent, han_sup
"""
import argparse
import copy
import json
import math
import os
import time

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from .common import set_seed, split_sentences
from .dataset import FlatCollator, HierCollator, load_examples
from .models import build_model, greedy_decode


def to_dev(batch, dev):
    return {k: v.to(dev) for k, v in batch.items()}


@torch.no_grad()
def dev_loss(model, loader, dev):
    model.eval()
    tot, n = 0.0, 0
    for b in loader:
        loss, _ = model(to_dev(b, dev))
        tot += loss.item() * len(b["labels"])
        n += len(b["labels"])
    model.train()
    return tot / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--model", default="google/flan-t5-base")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--max_passage", type=int, default=128)
    ap.add_argument("--max_src", type=int, default=512)
    ap.add_argument("--max_new", type=int, default=64)
    ap.add_argument("--aux_weight", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=None, help="cap per split, for debugging")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    set_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, f"preds_{a.variant}.jsonl")) and not a.force:
        print(f"[{a.variant}] predictions already exist in {a.out}; skipping (use --force to retrain)")
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = build_model(a.variant, a.model, a.aux_weight).to(dev)
    coll = FlatCollator(tok, a.max_src) if a.variant == "flat" else HierCollator(tok, a.max_passage)

    tr = load_examples(a.data, "train", a.limit)
    dv = load_examples(a.data, "dev", a.limit)
    te = load_examples(a.data, "test", a.limit)
    print(f"[{a.variant}] train {len(tr)} dev {len(dv)} test {len(te)} on {dev}", flush=True)
    tl = DataLoader(tr, batch_size=a.bs, shuffle=True, collate_fn=coll, num_workers=0)
    dl = DataLoader(dv, batch_size=a.bs * 2, collate_fn=coll)

    head = model.head_parameters()
    head_ids = {id(p) for p in head}
    body = [p for p in model.parameters() if id(p) not in head_ids]
    groups = [{"params": body, "lr": a.lr}] + ([{"params": head, "lr": a.head_lr}] if head else [])
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    steps = math.ceil(len(tl) / a.grad_accum) * a.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)

    log = {"variant": a.variant, "args": vars(a), "train_loss": [], "dev_loss": [],
           "n_params": sum(p.numel() for p in model.parameters()),
           "n_head_params": sum(p.numel() for p in head)}
    best, best_state, t0, step, run = 1e9, None, time.time(), 0, 0.0
    model.train()
    for ep in range(a.epochs):
        for i, b in enumerate(tl):
            loss, _ = model(to_dev(b, dev))
            (loss / a.grad_accum).backward()
            run += loss.item()
            if (i + 1) % a.grad_accum == 0 or i + 1 == len(tl):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
                step += 1
                if step % 25 == 0:
                    log["train_loss"].append([step, run / (25 * a.grad_accum)])
                    print(f"[{a.variant}] ep {ep+1} step {step}/{steps} loss {run/(25*a.grad_accum):.4f} "
                          f"{time.time()-t0:.0f}s", flush=True)
                    run = 0.0
        dl_loss = dev_loss(model, dl, dev)
        log["dev_loss"].append([ep + 1, dl_loss])
        print(f"[{a.variant}] epoch {ep+1} dev loss {dl_loss:.4f}", flush=True)
        if dl_loss < best:
            best = dl_loss
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    log["train_seconds"] = time.time() - t0
    model.load_state_dict(best_state)
    model.eval()
    if hasattr(model, "lam_a"):
        log["lambda_alpha"], log["lambda_beta"] = model.lam_a.item(), model.lam_s.item()

    preds = []
    for i in range(0, len(te), a.bs * 2):
        chunk = te[i:i + a.bs * 2]
        text, info = greedy_decode(model, to_dev(coll(chunk), dev), tok, a.max_new)
        for j, e in enumerate(chunk):
            r = {"qid": e["qid"], "question": e["question"], "profile": e["profile"], "target": e["target"],
                 "pred": text[j]}
            if "alpha" in info:
                r["alpha"] = [round(x, 4) for x in info["alpha"][j].tolist()]
                r["answers"] = e["answers"]
            if info.get("beta") is not None:
                r["sentences"] = [split_sentences(x) for x in e["answers"]]
                r["beta"] = [[round(x, 4) for x in row[:len(s)]]
                             for row, s in zip(info["beta"][j].tolist(), r["sentences"])]
            preds.append(r)
    log["total_seconds"] = time.time() - t0
    with open(os.path.join(a.out, f"preds_{a.variant}.jsonl"), "w", encoding="utf-8") as f:
        for r in preds:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(a.out, f"log_{a.variant}.json"), "w") as f:
        json.dump(log, f, indent=1)
    print(f"[{a.variant}] done in {log['total_seconds']:.0f}s; best dev loss {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
