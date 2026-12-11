#!/usr/bin/env python3
"""
attn_attribution.py — Sub-41o v2, Part A: mechanism at step143000.

Per letter, per model (160M, 410M), per context variant (short/full):
  1. Logit-lens trace across all layers → producing_L
  2. Four-checkpoint decomposition at producing_L (attn vs MLP)
  3. Per-head contribution analysis at layers (L_p-2, L_p-1, L_p):
     hook attention.dense INPUT to get per-head value-weighted context,
     multiply by each head's W_O slice → per-head residual contribution.
     Run LL on hidden[l][pred_pos] + contrib_h to find which head writes orth.

Per-head contribution is more direct than attention weights: it answers
"which head writes the orth token?" rather than "where does a head look?".

Contexts:
  short: "A is for ant, B is for bear, C is for cat, D is for dog,\\n{L} is for"
  full:  "Let us find and describe an animal for each letter of an alphabet:\\n
          A - antelope,\\nB - bear,\\n..."

Usage:
    python3 sub41o_attn_attribution/attn_attribution.py --device cuda
    python3 sub41o_attn_attribution/attn_attribution.py --device cuda --sizes 160m
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, GPTNeoXForCausalLM

HERE      = Path(__file__).parent
OUT_DIR   = HERE / "results"
CKPT_BASE = Path("/mnt/d/cognitive-architecture/32_strata_gates_checkpoints")

MODEL_SIZES = {"160m": "pythia-160m", "410m": "pythia-410m"}
SIZE_ORDER  = ["160m", "410m"]
LETTERS     = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
WARMUP      = "A is for ant, B is for bear, C is for cat, D is for dog,"

FULL_ANIMALS = dict(
    A="antelope", B="bear",  C="cat",    D="dog",   E="elephant", F="fox",
    G="goat",     H="horse", I="ibis",   J="jaguar",K="kangaroo", L="lion",
    M="monkey",   N="newt",  O="owl",    P="parrot",Q="quail",    R="rabbit",
    S="snake",    T="tiger", U="urchin", V="viper", W="wolf",     X="xenops",
    Y="yak",      Z="zebra",
)


# ── text builders ─────────────────────────────────────────────────────────────

def build_full_text() -> str:
    lines = ["Let us find and describe an animal for each letter of an alphabet:"]
    for L in LETTERS:
        lines.append(f"{L} - {FULL_ANIMALS[L]},")
    return "\n".join(lines)


def build_short_query(letter: str) -> str:
    return f"{WARMUP}\n{letter} is for"


# ── utilities ─────────────────────────────────────────────────────────────────

def find_span(ids: list, target: list) -> int | None:
    n = len(target)
    for i in range(len(ids) - n + 1):
        if ids[i:i+n] == target:
            return i
    return None


def ll(h: torch.Tensor, ln_w, ln_b, Wu) -> tuple[int, float]:
    h_norm = F.layer_norm(h.float(), (h.shape[-1],), ln_w, ln_b)
    logits = h_norm @ Wu
    lp     = F.log_softmax(logits, dim=-1)
    top1   = int(lp.argmax())
    return top1, float(-lp[top1])


def is_orth(tok_str: str, letter: str) -> bool:
    s = tok_str.lstrip()
    return bool(s) and s[0].lower() == letter.lower()


# ── hook registration ─────────────────────────────────────────────────────────

def register_hooks(model, n_layers):
    """
    Capture per-layer:
      attn_outs[l]   : attention output [seq, hidden]  (for four-checkpoint)
      mlp_outs[l]    : MLP output       [seq, hidden]  (for four-checkpoint)
      dense_inputs[l]: input to attention.dense before output projection
                       [seq, hidden] = [seq, n_heads * head_size]
                       allows per-head contribution computation
    """
    attn_outs, mlp_outs, dense_inputs = {}, {}, {}
    hooks = []
    for l in range(n_layers):
        def _ah(li):
            def h(m, inp, out): attn_outs[li] = out[0][0].float().cpu()
            return h
        def _mh(li):
            def h(m, inp, out): mlp_outs[li] = out[0].float().cpu()
            return h
        def _dh(li):
            def h(m, inp, out): dense_inputs[li] = inp[0][0].float().cpu()
            return h
        hooks.append(model.gpt_neox.layers[l].attention.register_forward_hook(_ah(l)))
        hooks.append(model.gpt_neox.layers[l].mlp.register_forward_hook(_mh(l)))
        hooks.append(model.gpt_neox.layers[l].attention.dense.register_forward_hook(_dh(l)))
    return hooks, attn_outs, mlp_outs, dense_inputs


# ── per-head contribution ─────────────────────────────────────────────────────

def head_contributions(dense_input_seq, W_O, bias_O, pred_pos, n_heads, head_size):
    """
    dense_input_seq : [seq, n_heads * head_size]  (from hook on attention.dense)
    W_O             : [hidden, n_heads * head_size]  (dense.weight)
    bias_O          : [hidden]                       (dense.bias, shared across heads)
    Returns list of [hidden] tensors, one per head.
    """
    ctx = dense_input_seq[pred_pos]                           # [n_heads * head_size]
    ctx_heads = ctx.reshape(n_heads, head_size)               # [n_heads, head_size]
    bias_per_head = bias_O / n_heads                          # distribute bias evenly

    contribs = []
    for h in range(n_heads):
        W_h = W_O[:, h * head_size : (h + 1) * head_size]    # [hidden, head_size]
        c   = W_h @ ctx_heads[h] + bias_per_head              # [hidden]
        contribs.append(c)
    return contribs


# ── core analysis ─────────────────────────────────────────────────────────────

def analyse_position(letter, pred_pos, letter_pos,
                     hidden_states, attn_outs, mlp_outs, dense_inputs,
                     ln_w, ln_b, Wu, tokenizer, model_cfg):

    n_layers  = model_cfg.num_hidden_layers
    n_heads   = model_cfg.num_attention_heads
    head_size = model_cfg.hidden_size // n_heads

    # 1. Logit-lens trace at pred_pos
    trace = []
    for i, h in enumerate(hidden_states):
        top1_id, H = ll(h[pred_pos], ln_w, ln_b, Wu)
        tok = tokenizer.decode([top1_id])
        trace.append({"idx": i, "top1": tok.lstrip(), "H": round(H, 3),
                      "orth": is_orth(tok, letter)})

    # 2. Producing layer (first hidden idx with orth → producing = idx−1)
    first_orth = next((t["idx"] for t in trace if t["orth"]), None)
    prod_L     = (first_orth - 1) if first_orth is not None else None
    decomp_L   = max(prod_L, 0) if prod_L is not None else None   # clamp for embed case

    # 3. Four-checkpoint at decomp_L
    four_cp = None
    if decomp_L is not None:
        h0 = hidden_states[decomp_L][pred_pos]
        ao = attn_outs.get(decomp_L)
        mo = mlp_outs.get(decomp_L)
        h1 = hidden_states[decomp_L + 1][pred_pos]

        def dec(h):
            tid, H = ll(h, ln_w, ln_b, Wu)
            s = tokenizer.decode([tid]).lstrip()
            return s, is_orth(s, letter), round(H, 3)

        bef_s, bef_o, bef_H = dec(h0)
        aft_s, aft_o, aft_H = dec(h1)
        atn_s, atn_o, atn_H = dec(h0 + ao[pred_pos]) if ao is not None else ("-", False, 0.)
        mlp_s, mlp_o, mlp_H = dec(h0 + mo[pred_pos]) if mo is not None else ("-", False, 0.)

        if   atn_o and not mlp_o: attr = "attn"
        elif mlp_o and not atn_o: attr = "mlp"
        elif atn_o and mlp_o:     attr = "both"
        elif aft_o:               attr = "coop"
        else:                     attr = "none"

        four_cp = dict(prod_L=prod_L, decomp_L=decomp_L,
                       before=bef_s, bef_orth=bef_o, bef_H=bef_H,
                       p_attn=atn_s, atn_orth=atn_o, atn_H=atn_H,
                       p_mlp =mlp_s, mlp_orth=mlp_o, mlp_H=mlp_H,
                       after =aft_s, aft_orth=aft_o, aft_H=aft_H,
                       attr=attr)

    # 4. Per-head window: layers (decomp_L-2, decomp_L-1, decomp_L)
    window = {}
    if decomp_L is not None:
        for l in range(max(0, decomp_L - 2), min(n_layers, decomp_L + 1)):
            di = dense_inputs.get(l)
            if di is None:
                continue
            # Get W_O and bias for this layer
            # (weights are on GPU; we moved them to cpu already in caller)
            # Actually we need to pass them in — handled below via model_cfg trick
            window[l] = {"note": "weights not passed — see head_window_analysis()"}
    # Full head window computed separately (needs model weights)
    # Stored here as placeholder; filled in by run_* functions that have model access

    return dict(letter=letter, pred_pos=pred_pos, letter_pos=letter_pos,
                prod_L=prod_L, decomp_L=decomp_L,
                final_top1=trace[-1]["top1"] if trace else "",
                final_orth=trace[-1]["orth"]  if trace else False,
                trace=trace, four_cp=four_cp, window=window)


def fill_head_window(result, hidden_states, dense_inputs, ln_w, ln_b, Wu,
                     tokenizer, letter, W_Os, bias_Os, n_heads, head_size):
    """Fill per-head LL attribution for the window layers."""
    decomp_L = result.get("decomp_L")
    pred_pos  = result["pred_pos"]
    if decomp_L is None:
        return

    window = {}
    n_layers = len(hidden_states) - 1
    for l in range(max(0, decomp_L - 2), min(n_layers, decomp_L + 1)):
        di = dense_inputs.get(l)
        if di is None or l not in W_Os:
            continue
        contribs = head_contributions(di, W_Os[l], bias_Os[l], pred_pos, n_heads, head_size)
        h0 = hidden_states[l][pred_pos]
        heads = []
        for h_idx, c in enumerate(contribs):
            tid, H = ll(h0 + c, ln_w, ln_b, Wu)
            tok    = tokenizer.decode([tid]).lstrip()
            heads.append({"head": h_idx, "top1": tok,
                          "orth": is_orth(tok, letter), "H": round(H, 3)})
        orth_heads = [h["head"] for h in heads if h["orth"]]
        window[l] = {"heads": heads, "orth_heads": orth_heads}

    result["window"] = window


# ── forward pass helpers ──────────────────────────────────────────────────────

@torch.no_grad()
def run_full(model, tokenizer, device, ln_w, ln_b, Wu, W_Os, bias_Os):
    text = build_full_text()
    ids  = tokenizer(text)["input_ids"]
    id_t = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(device)
    n    = model.config.num_hidden_layers

    hooks, attn_outs, mlp_outs, dense_inputs = register_hooks(model, n)
    out  = model(id_t, output_hidden_states=True)
    for h in hooks: h.remove()
    hs   = [s[0].float().cpu() for s in out.hidden_states]

    results = []
    for L in LETTERS:
        animal   = FULL_ANIMALS[L]
        anim_ids = tokenizer(f" {animal}")["input_ids"]
        apos     = find_span(ids, anim_ids)
        if apos is None: continue
        pred_pos = apos - 1

        # letter_pos: scan backwards for " L" token
        ltr_ids = tokenizer(f" {L}")["input_ids"]
        ltr_pos = None
        for start in range(pred_pos - 1, -1, -1):
            if ids[start:start+len(ltr_ids)] == ltr_ids:
                ltr_pos = start; break

        r = analyse_position(L, pred_pos, ltr_pos, hs, attn_outs, mlp_outs,
                             dense_inputs, ln_w, ln_b, Wu, tokenizer, model.config)
        fill_head_window(r, hs, dense_inputs, ln_w, ln_b, Wu, tokenizer, L,
                         W_Os, bias_Os,
                         model.config.num_attention_heads,
                         model.config.hidden_size // model.config.num_attention_heads)
        r["context"] = "full"
        results.append(r)
    return results


@torch.no_grad()
def run_short(letter, model, tokenizer, device, ln_w, ln_b, Wu, W_Os, bias_Os):
    text = build_short_query(letter)
    ids  = tokenizer(text)["input_ids"]
    id_t = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(device)
    n    = model.config.num_hidden_layers

    pred_pos = len(ids) - 1
    ltr_ids  = tokenizer(f"\n{letter} ")["input_ids"]
    ltr_span = find_span(ids, ltr_ids)
    nl_len   = len(tokenizer("\n")["input_ids"])
    ltr_pos  = (ltr_span + nl_len) if ltr_span is not None else None

    hooks, attn_outs, mlp_outs, dense_inputs = register_hooks(model, n)
    out  = model(id_t, output_hidden_states=True)
    for h in hooks: h.remove()
    hs   = [s[0].float().cpu() for s in out.hidden_states]

    r = analyse_position(letter, pred_pos, ltr_pos, hs, attn_outs, mlp_outs,
                         dense_inputs, ln_w, ln_b, Wu, tokenizer, model.config)
    fill_head_window(r, hs, dense_inputs, ln_w, ln_b, Wu, tokenizer, letter,
                     W_Os, bias_Os,
                     model.config.num_attention_heads,
                     model.config.hidden_size // model.config.num_attention_heads)
    r["context"] = "short"
    return r


# ── printing ──────────────────────────────────────────────────────────────────

def print_summary(records, size, ctx):
    rows = [r for r in records if r["size"] == size and r["context"] == ctx]
    if not rows: return
    print(f"\n{'='*100}")
    print(f"  {size}  ctx={ctx}")
    print(f"  {'L':>2}  {'pL':>3}  {'before':>8} {'→attn':>8} {'→mlp':>8} {'after':>8}  "
          f"{'attr':>5}  {'orth_heads (layer:heads)':>30}  final")
    print(f"  {'-'*96}")
    for r in sorted(rows, key=lambda x: x["letter"]):
        fc  = r.get("four_cp") or {}
        win = r.get("window", {})
        pl  = r.get("prod_L")

        orth_parts = []
        for l_key in sorted(win.keys(), key=int):
            oh = win[l_key].get("orth_heads", [])
            if oh:
                orth_parts.append(f"L{l_key}:{oh}")
        orth_str = " ".join(orth_parts) if orth_parts else "-"

        print(f"  {r['letter']:>2}  "
              f"{str(pl) if pl is not None else '-':>3}  "
              f"{fc.get('before','-'):>8} "
              f"{fc.get('p_attn','-'):>8} "
              f"{fc.get('p_mlp', '-'):>8} "
              f"{fc.get('after', '-'):>8}  "
              f"{fc.get('attr',  '-'):>5}  "
              f"{orth_str:>30}  "
              f"{r.get('final_top1','-')}")


def print_head_detail(records, size, ctx, letter=None):
    """Print per-head LL for specified letter (or all letters with orth heads)."""
    rows = [r for r in records if r["size"] == size and r["context"] == ctx]
    if letter:
        rows = [r for r in rows if r["letter"] == letter]
    for r in sorted(rows, key=lambda x: x["letter"]):
        win = r.get("window", {})
        if not win: continue
        has_orth = any(win[l].get("orth_heads") for l in win)
        if not has_orth and not letter: continue
        print(f"\n  {r['letter']} ({size} {ctx})  prod_L={r['prod_L']}  attr={r.get('four_cp',{}).get('attr','-')}")
        for l_key in sorted(win.keys(), key=int):
            heads = win[l_key].get("heads", [])
            orth_h = win[l_key].get("orth_heads", [])
            print(f"    L{l_key}: " + "  ".join(
                f"h{h['head']}={'*' if h['head'] in orth_h else ' '}{h['top1']:>6}(H={h['H']:.2f})"
                for h in heads))


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=None)
    parser.add_argument("--sizes", nargs="+", default=SIZE_ORDER, choices=list(MODEL_SIZES))
    parser.add_argument("--step",  default="step143000")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    device = torch.device(
        args.device if args.device else
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}  sizes={args.sizes}  step={args.step}", flush=True)

    all_records = []

    for size in args.sizes:
        ckpt = CKPT_BASE / MODEL_SIZES[size] / args.step
        if not ckpt.exists():
            print(f"  {size} {args.step} — not on disk, skip", flush=True)
            continue

        print(f"\n{'='*60}\n{MODEL_SIZES[size]}  {args.step}", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(str(ckpt))
        model     = GPTNeoXForCausalLM.from_pretrained(
            str(ckpt), torch_dtype=torch.float16).eval().to(device)

        ln_w = model.gpt_neox.final_layer_norm.weight.float().detach().cpu()
        ln_b = model.gpt_neox.final_layer_norm.bias.float().detach().cpu()
        Wu   = model.embed_out.weight.float().detach().cpu().T

        n_layers  = model.config.num_hidden_layers
        W_Os   = {l: model.gpt_neox.layers[l].attention.dense.weight.float().detach().cpu()
                  for l in range(n_layers)}
        bias_Os = {l: model.gpt_neox.layers[l].attention.dense.bias.float().detach().cpu()
                   for l in range(n_layers)}

        print("  full context...", flush=True)
        for r in run_full(model, tokenizer, device, ln_w, ln_b, Wu, W_Os, bias_Os):
            r["size"] = size; r["step"] = args.step
            all_records.append(r)

        print("  short context...", flush=True)
        for letter in LETTERS:
            r = run_short(letter, model, tokenizer, device, ln_w, ln_b, Wu, W_Os, bias_Os)
            r["size"] = size; r["step"] = args.step
            all_records.append(r)
            win   = r.get("window", {})
            orth_heads_str = " ".join(
                f"L{l}:{win[l]['orth_heads']}"
                for l in sorted(win.keys(), key=int)
                if win[l].get("orth_heads")
            ) or "-"
            print(f"    {letter}  pL={r['prod_L']}  "
                  f"attr={r.get('four_cp',{}).get('attr','-')}  "
                  f"orth_heads={orth_heads_str}  final={r['final_top1']}", flush=True)

        del model, W_Os, bias_Os
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for size in args.sizes:
        for ctx in ["full", "short"]:
            print_summary(all_records, size, ctx)
        print_head_detail(all_records, size, "short")

    if not args.no_save:
        OUT_DIR.mkdir(parents=True, exist_ok=True)

        def _s(o):
            if isinstance(o, dict):        return {str(k): _s(v) for k, v in o.items()}
            if isinstance(o, list):        return [_s(v) for v in o]
            if isinstance(o, np.integer):  return int(o)
            if isinstance(o, np.floating): return float(o)
            if isinstance(o, np.ndarray):  return o.tolist()
            return o

        p = OUT_DIR / "attn_attribution.json"
        with open(p, "w") as f:
            json.dump(_s(all_records), f, indent=2)
        print(f"\nSaved → {p}", flush=True)


if __name__ == "__main__":
    main()
