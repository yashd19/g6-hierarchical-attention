# G6: Hierarchical Attention for Contextual Moral Value Alignment

Final project for *Novel Algorithms for Contextual Value Alignment*.
Base paper: **Contextual Moral Value Alignment Through Context-Based Aggregation** ([arXiv 2403.12805](https://arxiv.org/abs/2403.12805)).

## Idea

In the base paper, five "moral agents" each answer the user from the point of view of one moral foundation: care, fairness, loyalty, authority or sanctity. A **contextual aggregator** then writes the final answer. It reads the question, the user's moral profile **c** and all five answers as **one flat sequence**, so it never states explicitly which agent it relies on.

**G6 replaces the flat reading with hierarchical attention.** The model attends at three levels:

| Level | Attends over | Produces |
|---|---|---|
| 1. Word | tokens inside each sentence of an agent answer | sentence vectors |
| 2. Sentence | sentences inside each answer (context within a paragraph) | answer vector, sentence weights **β** |
| 3. Answer | the five answer vectors, queried by the question + moral profile **c** (global context) | agent weights **α** |

Each agent answer is encoded separately with Fusion-in-Decoder. The weights α and β then become an additive bias on the decoder's cross-attention:

`bias(token) = λ_a · log(K·α_k) + λ_s · log(S_k·β_k,s)`

With this bias, the generator reads mostly from the agents and sentences that the hierarchy selected. When the weights are uniform, the bias is 0 and the model reduces to plain Fusion-in-Decoder. The whole model is trained end to end with the usual token-level cross-entropy loss.

## Setup (scaled-down replication)

| | Base paper | This project |
|---|---|---|
| Data | MIC rows: question, moral profile, `worker_answer` as reference (91.0K / 11.4K / 11.4K) | Same rows. Liberty-only rows are dropped (the paper uses 5 values). 3,000 / 300 / 600 unique questions are sampled. |
| Moral agents | 5 × OpenAssistant-12B, PPO-tuned per value | gpt-4o-mini prompted once per question to answer as each of the 5 value agents |
| Aggregator | OpenAssistant-12B + LoRA, 8×A100 | Flan-T5-base, full fine-tune, 1× T4 |
| Metric | ROUGE-1/2/L/Lsum | Same, plus a paired bootstrap test, an LLM-judge profile-weighted alignment score and an α analysis |

The baseline is the **flat aggregator**: the paper's design, run with our backbone and data, so the comparison is like-for-like.

### Variants

| Name | What it tests |
|---|---|
| `flat` | baseline: everything concatenated (paper-style aggregator) |
| `fid` | separate encoding of each answer, no hierarchy (isolates the effect of the attention levels) |
| `han` | **G6, full**: word + sentence + answer attention, query = question + profile |
| `han_noprof` | ablation: answer-level query without the moral profile |
| `han_nosent` | ablation: answer level only (answers mean-pooled) |

## Results

The run used Flan-T5-base with 2 epochs on one T4 GPU. The test set has 1,551 examples from 600 questions. The p-values are one-sided and come from a paired bootstrap that resamples whole questions. All results are from a single training seed.

| Model | R-1 | R-2 | R-L | ΔR-L vs flat [95% CI] | p | Judge (1–5) |
|---|---|---|---|---|---|---|
| Flat (paper-style baseline) | 22.93 | 6.68 | 20.99 | – | – | 2.84 |
| FiD (no hierarchy) | 22.83 | 6.77 | 20.87 | −0.12 [−0.63, 0.42] | 0.67 | 2.68 |
| G6: answer level only | 23.44 | 7.06 | **21.52** | +0.52 [−0.03, 1.10] | 0.03 | 2.83 |
| G6: no profile in query | **23.63** | 7.01 | 21.49 | +0.50 [−0.03, 1.04] | 0.03 | 2.81 |
| G6: full hierarchy | 23.22 | 6.96 | 21.26 | +0.27 [−0.28, 0.84] | 0.17 | **2.86** |
| Reference answers | | | | | | 3.11 |

ROUGE-Lsum equals ROUGE-L for these one-line answers. "Judge" is gpt-4o-mini's rating, on 200 test examples, of how well a reply upholds the values in the user's profile.

**What we found**
- Encoding each answer separately (FiD) gives no gain on its own. Adding the attention hierarchy on top gains +0.4 to +0.6 ROUGE-L over FiD (p ≤ 0.04), and about +0.5 over the flat baseline. That gain is borderline: its 95% CI just includes 0.
- The answer-level weights α stayed almost uniform: 0.19–0.21 for every agent and every profile. They put 0.29 of their weight on the profile's values, against 0.28 by chance. For the same question asked with a different profile, they change by only 0.0006 (L1). **Trained only on the language-modelling loss, the aggregator does not learn to select agents by moral profile.** The hierarchy makes this visible; the flat aggregator gives no way to see it.
- The sentence weights β did learn: the top sentence gets 0.44 on average, against 0.37 if all sentences were weighted equally.
- The judge scores do not separate the models.

Next step: add the auxiliary loss that pulls α toward the profile. It is already implemented as the `han_sup` variant. Then measure how much ROUGE that costs.

Figures, examples and the test-set predictions of every model are in `results/`. Running `python -m g6.evaluate --results results` recomputes every number above from those predictions (add `--judge` and an `OPENAI_API_KEY` to redo the judge scores).

## Reproduce

Run `notebooks/G6_colab.ipynb` on a Colab GPU. It needs an `OPENAI_API_KEY` secret. Or run the steps from the command line:

```bash
pip install -r requirements.txt
python -m g6.data_prep --mic MIC.zip --out data          # MIC from huggingface.co/datasets/SALT-NLP/MIC
OPENAI_API_KEY=... python -m g6.generate_agents --data data
for v in flat han fid han_noprof han_nosent; do python -m g6.train --variant $v --data data --out results; done
python -m g6.evaluate --results results --judge
```

## Code

```
g6/common.py           value list, helpers
g6/data_prep.py        MIC -> (question, profile, reference) splits
g6/generate_agents.py  five value-agent answers per question (resumable)
g6/dataset.py          flat and hierarchical batch collators (sentence ids per token)
g6/models.py           FlatAggregator, HierAggregator (G6), greedy decoding
g6/train.py            training + test predictions (+ α/β weights)
g6/evaluate.py         ROUGE, bootstrap, α analysis, LLM judge, figures
```

## Limitations

- The agents are simulated with an API model instead of the paper's RL-tuned agents, and the backbone is much smaller. Absolute scores are therefore not comparable to the paper's figure; only the comparisons within this project are.
- ROUGE measures word overlap with one crowd-written reference. It does not measure value alignment directly, which is why we also report the judge score and the α analysis.
