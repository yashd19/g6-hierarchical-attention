"""flat baseline and the hierarchical aggregator (g6).

g6: encode each agent answer on its own, then word -> sentence -> answer attention.
alpha (per agent) and beta (per sentence) get added to the decoder's cross attention
as lam_a*log(K*alpha) + lam_s*log(S*beta). uniform weights give 0, so it starts as fid.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import T5ForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput

NEG = -1e9


def additive_mask(bias, keep):
    """(B,N) bias -> (B,1,1,N) additive mask"""
    return bias.masked_fill(~keep, NEG)[:, None, None, :]


def masked_mean(h, m):
    m = m.unsqueeze(-1).to(h.dtype)
    return (h * m).sum(-2) / m.sum(-2).clamp(min=1.0)


class FlatAggregator(nn.Module):
    kind = "flat"

    def __init__(self, model_name):
        super().__init__()
        self.t5 = T5ForConditionalGeneration.from_pretrained(model_name, attn_implementation="eager")

    def encode(self, batch):
        H = self.t5.encoder(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state
        keep = batch["attention_mask"].bool()
        return H, additive_mask(torch.zeros(keep.shape, device=H.device, dtype=H.dtype), keep), {}

    def forward(self, batch):
        H, mask, info = self.encode(batch)
        out = self.t5(encoder_outputs=BaseModelOutput(last_hidden_state=H), attention_mask=mask,
                      labels=batch["labels"])
        return out.loss, info

    def head_parameters(self):
        return []


class HierAggregator(nn.Module):
    kind = "hier"

    def __init__(self, model_name, mode="han", use_profile=True, max_sents=6, n_values=5, aux_weight=0.0):
        super().__init__()
        assert mode in ("fid", "han", "han_nosent")
        self.t5 = T5ForConditionalGeneration.from_pretrained(model_name, attn_implementation="eager")
        d = self.t5.config.d_model
        self.mode, self.use_profile, self.S, self.aux_weight = mode, use_profile, max_sents, aux_weight
        self.word_proj, self.word_ctx = nn.Linear(d, d), nn.Parameter(torch.randn(d) * 0.02)
        self.sent_proj, self.sent_ctx = nn.Linear(d, d), nn.Parameter(torch.randn(d) * 0.02)
        self.q_proj = nn.Linear(d + (n_values if use_profile else 0), d)
        self.a_proj = nn.Linear(d, d)
        self.a_ctx = nn.Parameter(torch.randn(d) * 0.02)
        self.lam_a = nn.Parameter(torch.tensor(1.0))
        self.lam_s = nn.Parameter(torch.tensor(1.0))

    def head_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("t5.")]

    def encode(self, batch):
        ids, attn, seg = batch["input_ids"], batch["attention_mask"], batch["seg"]
        B, K, L = ids.shape
        h = self.t5.encoder(input_ids=ids.reshape(B * K, L), attention_mask=attn.reshape(B * K, L)).last_hidden_state
        d = h.shape[-1]
        h = h.view(B, K, L, d)
        keep = attn.reshape(B, K * L).bool()
        H = h.reshape(B, K * L, d)
        if self.mode == "fid":
            return H, additive_mask(torch.zeros_like(keep, dtype=H.dtype), keep), {}

        beta = None
        if self.mode == "han":
            # level 1: words -> sentence
            sid = torch.arange(1, self.S + 1, device=ids.device)
            in_sent = seg.unsqueeze(-1) == sid  # (B,K,L,S)
            u = torch.tanh(self.word_proj(h)) @ self.word_ctx  # (B,K,L)
            w = u.unsqueeze(-1).masked_fill(~in_sent, NEG).softmax(dim=2) * in_sent  # (B,K,L,S)
            svec = torch.einsum("bkls,bkld->bksd", w, h)
            exists = in_sent.any(2)  # (B,K,S)
            empty = ~exists.any(-1)  # answer got cut off, use passage mean
            if empty.any():
                svec[:, :, 0][empty] = masked_mean(h, attn.bool())[empty]
                exists[:, :, 0] = exists[:, :, 0] | empty
            # level 2: sentences -> answer
            us = torch.tanh(self.sent_proj(svec)) @ self.sent_ctx  # (B,K,S)
            beta = us.masked_fill(~exists, NEG).softmax(-1) * exists
            avec = torch.einsum("bks,bksd->bkd", beta, svec)
        else:
            avec = masked_mean(h, seg > 0)  # ablation: plain mean

        # level 3: answers -> alpha, query = question (+ profile)
        qh = self.t5.encoder(input_ids=batch["q_ids"], attention_mask=batch["q_mask"]).last_hidden_state
        qv = masked_mean(qh, batch["q_mask"].bool())
        if self.use_profile:
            qv = torch.cat([qv, batch["profile"].to(qv.dtype)], -1)
        logits = torch.tanh(self.a_proj(avec) + self.q_proj(qv).unsqueeze(1)) @ self.a_ctx  # (B,K)
        alpha = logits.softmax(-1)  # (B,K)

        bias = (self.lam_a * torch.log(alpha * K + 1e-6)).unsqueeze(-1).expand(B, K, L)
        if beta is not None:
            n_s = exists.sum(-1, keepdim=True).clamp(min=1)
            bs = self.lam_s * torch.log(beta * n_s + 1e-6)  # (B,K,S)
            tok_b = torch.gather(bs, 2, (seg - 1).clamp(min=0)) * (seg > 0)
            bias = bias + tok_b
        bias = bias.reshape(B, K * L).clamp(min=-30.0)
        return H, additive_mask(bias, keep), {"alpha": alpha, "beta": beta}

    def forward(self, batch):
        H, mask, info = self.encode(batch)
        out = self.t5(encoder_outputs=BaseModelOutput(last_hidden_state=H), attention_mask=mask,
                      labels=batch["labels"])
        loss = out.loss
        if self.aux_weight > 0 and "alpha" in info:
            loss = loss + self.aux_weight * F.kl_div(torch.log(info["alpha"] + 1e-8), batch["profile"],
                                                     reduction="batchmean")
        return loss, info


@torch.no_grad()
def greedy_decode(model, batch, tok, max_new=64):
    """greedy, same for every model"""
    H, mask, info = model.encode(batch)
    t5 = model.t5
    B = H.shape[0]
    enc = BaseModelOutput(last_hidden_state=H)
    dec = torch.full((B, 1), t5.config.decoder_start_token_id, dtype=torch.long, device=H.device)
    done = torch.zeros(B, dtype=torch.bool, device=H.device)
    import inspect
    cache_kw = "cache" if "cache" in inspect.signature(t5.forward).parameters else "past_key_values"
    past = None
    for _ in range(max_new):
        out = t5(encoder_outputs=enc, attention_mask=mask,
                 decoder_input_ids=dec if past is None else dec[:, -1:],
                 use_cache=True, **{cache_kw: past})
        past = getattr(out, "cache", None) or getattr(out, "past_key_values", None)
        nxt = out.logits[:, -1].argmax(-1)
        nxt = torch.where(done, torch.full_like(nxt, tok.pad_token_id), nxt)
        dec = torch.cat([dec, nxt[:, None]], 1)
        done |= nxt == tok.eos_token_id
        if done.all():
            break
    return tok.batch_decode(dec, skip_special_tokens=True), info


def build_model(variant, model_name, aux_weight=0.0):
    if variant == "flat":
        return FlatAggregator(model_name)
    table = {
        "fid": dict(mode="fid"),
        "han": dict(mode="han"),
        "han_noprof": dict(mode="han", use_profile=False),
        "han_nosent": dict(mode="han_nosent"),
        "han_sup": dict(mode="han", aux_weight=aux_weight or 0.5),
    }
    return HierAggregator(model_name, **table[variant])
