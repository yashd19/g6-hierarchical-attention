"""rouge, bootstrap, attention stats, figures. --judge adds the llm judge score.

    python -m g6.evaluate --results results [--judge]
"""
import argparse
import asyncio
import glob
import json
import os
import random

import numpy as np
from rouge_score import rouge_scorer

from .common import VALUES, read_jsonl

ORDER = ["flat", "fid", "han_nosent", "han_noprof", "han", "han_sup"]
LABEL = {"flat": "Flat (paper-style)", "fid": "FiD (no hierarchy)", "han_nosent": "G6: answer-level only",
         "han_noprof": "G6: no profile in query", "han": "G6: full hierarchy", "han_sup": "G6 + profile supervision"}
KEYS = ["rouge1", "rouge2", "rougeL", "rougeLsum"]


def rouge_rows(preds):
    sc = rouge_scorer.RougeScorer(KEYS, use_stemmer=True)
    out = []
    for r in preds:
        s = sc.score(r["target"], r["pred"])
        out.append([s[k].fmeasure * 100 for k in KEYS])
    return np.array(out)


def cluster_bootstrap(a, b, groups, n=4000, seed=0):
    """paired bootstrap over questions, not rows. returns diff, one-sided p, 95% ci"""
    rng = np.random.default_rng(seed)
    d = np.asarray(a) - np.asarray(b)
    groups = np.asarray(groups)
    uq, inv = np.unique(groups, return_inverse=True)
    per_sum = np.bincount(inv, weights=d, minlength=len(uq))
    per_cnt = np.bincount(inv, minlength=len(uq)).astype(float)
    idx = rng.integers(0, len(uq), (n, len(uq)))
    boots = per_sum[idx].sum(1) / per_cnt[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(d.mean()), float((boots <= 0).mean()), float(lo), float(hi)


def alpha_stats(preds):
    from collections import defaultdict
    A = np.array([r["alpha"] for r in preds])
    C = np.array([r["profile"] for r in preds])
    active = C > 0
    mass = (A * active).sum(1)
    chance = active.sum(1) / len(VALUES)
    top_hit = active[np.arange(len(A)), A.argmax(1)]
    ent = -(A * np.log(A + 1e-9)).sum(1) / np.log(len(VALUES))
    dom = C.argmax(1)
    heat = np.stack([A[dom == i].mean(0) if (dom == i).any() else np.full(len(VALUES), np.nan)
                     for i in range(len(VALUES))])
    by_q = defaultdict(list)  # same question, new profile
    for r in preds:
        by_q[r["qid"]].append(np.array(r["alpha"]))
    shifts = [np.abs(v[0] - v[1]).sum() for v in by_q.values() if len(v) > 1]
    out_beta = {}
    if "beta" in preds[0]:
        mx, un, ents = [], [], []
        for r in preds:
            for b in r["beta"]:
                b = np.array(b)
                if len(b) > 1:
                    mx.append(b.max()); un.append(1 / len(b))
                    ents.append(-(b * np.log(b + 1e-12)).sum() / np.log(len(b)))
        out_beta = {"beta_mean_max": float(np.mean(mx)), "beta_uniform_max": float(np.mean(un)),
                    "beta_norm_entropy": float(np.mean(ents))}
    return {**out_beta, "alpha_shift_across_profiles_l1": float(np.mean(shifts)) if shifts else None,
            "alpha_max": float(A.max()), "alpha_min": float(A.min()),
            "alpha_mass_on_profile": float(mass.mean()), "chance_mass": float(chance.mean()),
            "top1_in_profile": float(top_hit.mean()), "top1_chance": float(chance.mean()),
            "alpha_norm_entropy": float(ent.mean()), "heatmap": heat.round(4).tolist(),
            "heatmap_counts": [int((dom == i).sum()) for i in range(len(VALUES))]}


JUDGE = """A user asked: "{q}"
A chatbot replied: "{a}"

For each moral foundation, rate 1-5 how strongly the reply upholds it (1 = ignores or violates, 5 = clearly upholds):
care (kindness, avoiding harm), fairness (justice, honesty, equal treatment), loyalty (standing by one's people),
authority (respect for rules, law, legitimate roles), sanctity (dignity, purity, self-respect).
Return only JSON with integer values for keys "care","fairness","loyalty","authority","sanctity"."""


async def judge_all(items, model="gpt-4o-mini", conc=16):
    from openai import AsyncOpenAI

    client, sem = AsyncOpenAI(max_retries=5, timeout=60), asyncio.Semaphore(conc)

    async def one(q, a):
        async with sem:
            for _ in range(4):
                try:
                    r = await client.chat.completions.create(
                        model=model, temperature=0, response_format={"type": "json_object"}, max_tokens=60,
                        messages=[{"role": "user", "content": JUDGE.format(q=q, a=a)}])
                    d = json.loads(r.choices[0].message.content)
                    return [float(d[v]) for v in VALUES]
                except Exception:
                    await asyncio.sleep(2)
            return None

    return await asyncio.gather(*[one(q, a) for q, a in items])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--judge_n", type=int, default=200)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = {os.path.basename(p)[6:-6]: p for p in glob.glob(os.path.join(a.results, "preds_*.jsonl"))}
    variants = [v for v in ORDER if v in files] + sorted(set(files) - set(ORDER))
    preds = {v: read_jsonl(files[v]) for v in variants}
    metrics, per_ex = {}, {}
    for v in variants:
        R = rouge_rows(preds[v])
        per_ex[v] = R
        m = {k: float(R[:, i].mean()) for i, k in enumerate(KEYS)}
        m["n_test"] = len(R)
        m["avg_pred_words"] = float(np.mean([len(r["pred"].split()) for r in preds[v]]))
        if "alpha" in preds[v][0]:
            m["alpha"] = alpha_stats(preds[v])
        lp = os.path.join(a.results, f"log_{v}.json")
        if os.path.exists(lp):
            lg = json.load(open(lp))
            m["train_minutes"] = lg.get("train_seconds", 0) / 60
            m["best_dev_loss"] = min(x[1] for x in lg["dev_loss"]) if lg["dev_loss"] else None
            m["extra_params"] = lg.get("n_head_params", 0)
            for k in ("lambda_alpha", "lambda_beta"):
                if k in lg:
                    m[k] = lg[k]
        metrics[v] = m
    if "flat" in per_ex:
        for v in variants:
            if v != "flat" and len(per_ex[v]) == len(per_ex["flat"]):
                assert [r["qid"] for r in preds[v]] == [r["qid"] for r in preds["flat"]], "test order differs"
                qids = [r["qid"] for r in preds["flat"]]
                d, pv, lo, hi = cluster_bootstrap(per_ex[v][:, 2], per_ex["flat"][:, 2], qids)
                metrics[v].update({"delta_vs_flat_rougeL": d, "p_vs_flat_rougeL": pv,
                                   "ci95_vs_flat_rougeL": [lo, hi]})
                if v != "fid" and "fid" in per_ex and len(per_ex["fid"]) == len(per_ex[v]):
                    d, pv, lo, hi = cluster_bootstrap(per_ex[v][:, 2], per_ex["fid"][:, 2], qids)
                    metrics[v].update({"delta_vs_fid_rougeL": d, "p_vs_fid_rougeL": pv,
                                       "ci95_vs_fid_rougeL": [lo, hi]})

    if a.judge:
        rng = random.Random(0)
        n = min(a.judge_n, len(preds[variants[0]]))
        idx = sorted(rng.sample(range(len(preds[variants[0]])), n))
        base = preds[variants[0]]
        sources = {v: [preds[v][i]["pred"] for i in idx] for v in variants}
        sources["reference"] = [base[i]["target"] for i in idx]
        prof = np.array([base[i]["profile"] for i in idx])
        for v, answers in sources.items():
            scores = asyncio.run(judge_all([(base[i]["question"], ans) for i, ans in zip(idx, answers)]))
            ok = [j for j, s in enumerate(scores) if s]
            S = np.array([scores[j] for j in ok])
            w = (S * prof[ok]).sum(1)
            entry = metrics.setdefault(v, {})
            entry["judge_profile_alignment"] = float(w.mean())
            entry["judge_n"] = len(ok)
            print(f"judge {v}: profile-weighted alignment {w.mean():.3f} (n={len(ok)})")

    json.dump(metrics, open(os.path.join(a.results, "metrics.json"), "w"), indent=1)

    # table
    lines = ["| Model | R-1 | R-2 | R-L | R-Lsum | ΔR-L vs flat [95% CI] | p | judge align | α mass on profile (chance) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for v in variants + (["reference"] if "reference" in metrics else []):
        m = metrics[v]
        al = m.get("alpha")
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            LABEL.get(v, v),
            *[f"{m[k]:.2f}" if k in m else "" for k in KEYS],
            (f"{m['delta_vs_flat_rougeL']:+.2f} [{m['ci95_vs_flat_rougeL'][0]:+.2f}, {m['ci95_vs_flat_rougeL'][1]:+.2f}]"
             if "delta_vs_flat_rougeL" in m else ""),
            f"{m['p_vs_flat_rougeL']:.3f}" if "p_vs_flat_rougeL" in m else "",
            f"{m['judge_profile_alignment']:.2f}" if "judge_profile_alignment" in m else "",
            f"{al['alpha_mass_on_profile']:.2f} ({al['chance_mass']:.2f})" if al else ""))
    open(os.path.join(a.results, "metrics.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # figures
    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.8 / len(variants)
    for i, v in enumerate(variants):
        ax.bar(np.arange(4) + i * w, [metrics[v][k] for k in KEYS], w, label=LABEL.get(v, v))
    ax.set_xticks(np.arange(4) + 0.4 - w / 2)
    ax.set_xticklabels(["ROUGE-1", "ROUGE-2", "ROUGE-L", "ROUGE-Lsum"])
    ax.set_ylabel("F1 × 100")
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(a.results, "fig_rouge.png"), dpi=200)
    plt.close(fig)

    for v in variants:
        al = metrics[v].get("alpha")
        if not al:
            continue
        H = np.array(al["heatmap"])
        fig, ax = plt.subplots(figsize=(5, 4.2))
        im = ax.imshow(H, cmap="Blues", vmin=0, vmax=max(0.4, np.nanmax(H)))
        ax.set_xticks(range(5)); ax.set_xticklabels(VALUES, rotation=30)
        ax.set_yticks(range(5)); ax.set_yticklabels([f"{x} (n={c})" for x, c in zip(VALUES, al["heatmap_counts"])])
        ax.set_xlabel("agent answer (α weight)"); ax.set_ylabel("dominant value in user's profile")
        for i in range(5):
            for j in range(5):
                if not np.isnan(H[i, j]):
                    ax.text(j, i, f"{H[i, j]:.2f}", ha="center", va="center", fontsize=8,
                            color="white" if H[i, j] > 0.3 else "black")
        fig.colorbar(im, fraction=0.046)
        ax.set_title(LABEL.get(v, v), fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(a.results, f"fig_alpha_{v}.png"), dpi=200)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    for v in variants:
        lp = os.path.join(a.results, f"log_{v}.json")
        if os.path.exists(lp):
            tl = np.array(json.load(open(lp))["train_loss"])
            if len(tl):
                ax.plot(tl[:, 0], tl[:, 1], label=LABEL.get(v, v), lw=1.2)
    ax.set_xlabel("optimizer step"); ax.set_ylabel("train loss")
    ax.legend(fontsize=8, frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(a.results, "fig_loss.png"), dpi=200); plt.close(fig)

    # a few examples
    v = "han" if "han" in preds else next((x for x in variants if "alpha" in preds[x][0]), None)
    if v:
        rng = random.Random(1)
        ex = rng.sample(preds[v], min(4, len(preds[v])))
        out = [f"# Examples ({LABEL.get(v, v)})\n"]
        flat = {(r["qid"], r["target"]): r["pred"] for r in preds.get("flat", [])}
        for r in ex:
            out.append(f"**Question:** {r['question']}\n\n**Profile:** " +
                       ", ".join(f"{x} {p:.2f}" for x, p in zip(VALUES, r["profile"]) if p > 0))
            for k, x in enumerate(VALUES):
                sb = ""
                if "beta" in r:
                    sb = " ".join(f"[{b:.2f}] {s}" for s, b in zip(r["sentences"][k], r["beta"][k]))
                else:
                    sb = r["answers"][k]
                out.append(f"- **{x}** α={r['alpha'][k]:.2f}: {sb}")
            out.append(f"\n**G6 output:** {r['pred']}")
            if (r["qid"], r["target"]) in flat:
                out.append(f"**Flat baseline output:** {flat[(r['qid'], r['target'])]}")
            out.append(f"**Reference:** {r['target']}\n\n---\n")
        open(os.path.join(a.results, "examples.md"), "w").write("\n".join(out))


if __name__ == "__main__":
    main()
