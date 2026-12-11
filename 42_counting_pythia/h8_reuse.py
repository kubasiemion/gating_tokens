#!/usr/bin/env python3
"""
h8_reuse.py — Exp 42: does L10h8 (410M) fire outside counting prompts?

Tests whether h8 is a carry-aware digit reader (counting-specific) or a
general structural-transition head (reused across tasks).

Prompt families:
  dec     — decimal carry, exp 33 format ("State is N. Incrementing to")
  roman   — Roman numeral IX→X transition vs plain
  animal  — letter-animal task, Sub-41o short context
  readinc — explicit read/inc operations: does h8 fire at 'inc' but not 'read'?

Per prompt: h8 VO rank vs next-best rank at L10.
"""

from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, GPTNeoXForCausalLM

CKPT  = Path("/mnt/d/cognitive-architecture/32_strata_gates_checkpoints/pythia-410m/step143000")
LAYER = 10
HEAD  = 8
ANIMAL_CTX = "A is for ant, B is for bear, C is for cat, D is for dog,\n"

PROMPTS = [
    # ── decimal carry (exp 33 format) ─────────────────────────────────
    ("dec_plain",
     "State is 4. Incrementing to 5. State is 5. Incrementing to",   " 6"),
    ("dec_carry9",
     "State is 8. Incrementing to 9. State is 9. Incrementing to",   " 10"),
    ("dec_carry99",
     "State is 98. Incrementing to 99. State is 99. Incrementing to", " 100"),

    # ── Roman numerals (exp 36 territory) ─────────────────────────────
    # plain: no restructuring (VI→VII is trivial)
    ("roman_plain",
     "I, II, III, IV, V, VI,",   " VII"),
    # carry: IX→X is the Roman structural transition
    ("roman_carry",
     "V, VI, VII, VIII, IX,",    " X"),

    # ── letter-animal, Sub-41o short context ──────────────────────────
    ("animal_D",  ANIMAL_CTX + "D is for",  " dog"),
    ("animal_M",  ANIMAL_CTX + "M is for",  None),   # resolve at runtime
    ("animal_E",  ANIMAL_CTX + "E is for",  None),

    # ── read/inc: explicit operation labels ───────────────────────────
    # pred_pos is at the operation keyword; we predict the number that follows
    ("readinc_inc",
     "read 1, read 1, inc 2, read 2, read 2, inc 3, read 3, inc",   " 4"),
    ("readinc_read",
     "read 1, read 1, inc 2, read 2, read 2, inc 3, read 3, read",  " 3"),
]


def resolve_target(prefix, expected_str, model, tokenizer, device):
    """Return (target_id, prefix_ids). If expected_str is None, use model top-1."""
    prefix_ids = tokenizer(prefix)["input_ids"]
    if expected_str is not None:
        full_ids  = tokenizer(prefix + expected_str)["input_ids"]
        target_id = full_ids[len(prefix_ids)]
    else:
        id_t = torch.tensor(prefix_ids).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(id_t).logits[0, -1].float().cpu()
        target_id = int(logits.argmax())
        expected_str = tokenizer.decode([target_id])
    return target_id, prefix_ids, expected_str


def logit_lens_rank(h, ln_w, ln_b, Wu, target_id):
    h_norm = F.layer_norm(h.float(), (h.shape[-1],), ln_w, ln_b)
    logits = h_norm @ Wu
    return int((logits > logits[target_id]).sum().item())


@torch.no_grad()
def attribute_h8(prefix_ids, target_id, model, device, ln_w, ln_b, Wu):
    """Return rank of target for every head at LAYER; also final model p_correct."""
    n_heads   = model.config.num_attention_heads
    head_size = model.config.hidden_size // n_heads

    ctx_store = {}
    def hook(module, inp, out):
        ctx_store["ctx"] = inp[0].detach().cpu().float()
    handle = model.gpt_neox.layers[LAYER].attention.dense.register_forward_hook(hook)

    id_t = torch.tensor(prefix_ids, dtype=torch.long).unsqueeze(0).to(device)
    out  = model(id_t, output_hidden_states=True)
    handle.remove()

    pred_pos = len(prefix_ids) - 1
    h_prev   = out.hidden_states[LAYER][0, pred_pos].float().cpu()
    ctx      = ctx_store["ctx"][0, pred_pos]

    W_O = model.gpt_neox.layers[LAYER].attention.dense.weight.float().detach().cpu()
    b_O = model.gpt_neox.layers[LAYER].attention.dense.bias.float().detach().cpu()

    ranks = []
    for h in range(n_heads):
        ctx_h   = ctx[h * head_size : (h + 1) * head_size]
        W_O_h   = W_O[:, h * head_size : (h + 1) * head_size]
        contrib = h_prev + W_O_h @ ctx_h + b_O / n_heads
        ranks.append(logit_lens_rank(contrib, ln_w, ln_b, Wu, target_id))

    lp = F.log_softmax(out.logits[0, pred_pos].float().cpu(), dim=-1)
    p_correct = float(lp[target_id].exp())
    return ranks, p_correct


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  layer={LAYER}  head={HEAD}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(CKPT))
    model     = GPTNeoXForCausalLM.from_pretrained(
        str(CKPT), torch_dtype=torch.float16).eval().to(device)

    ln_w = model.gpt_neox.final_layer_norm.weight.float().detach().cpu()
    ln_b = model.gpt_neox.final_layer_norm.bias.float().detach().cpu()
    Wu   = model.embed_out.weight.float().detach().cpu().T

    n_heads = model.config.num_attention_heads
    print(f"n_heads={n_heads}  (testing h{HEAD})\n")

    rows = []
    for name, prefix, expected_str in PROMPTS:
        target_id, prefix_ids, expected_str = resolve_target(
            prefix, expected_str, model, tokenizer, device)
        ranks, p_correct = attribute_h8(prefix_ids, target_id,
                                        model, device, ln_w, ln_b, Wu)

        h8_rank    = ranks[HEAD]
        other_ranks = [r for i, r in enumerate(ranks) if i != HEAD]
        next_best  = min(other_ranks)
        in_top3    = h8_rank < 3

        rows.append((name, expected_str, h8_rank, next_best, in_top3, p_correct))
        marker = " ★" if in_top3 else ""
        print(f"  {name:<20}  target={repr(expected_str):<10}  "
              f"h8={h8_rank:>5}  next_best={next_best:>5}  "
              f"p={p_correct:.3f}{marker}")

    print(f"\n{'='*70}")
    print(f"  Summary: h8 in top-3")
    for name, expected_str, h8_rank, next_best, in_top3, p in rows:
        symbol = "★ YES" if in_top3 else "  no"
        ratio  = f"({next_best/max(h8_rank,1):.0f}× margin)" if h8_rank > 0 else "(top-1)"
        print(f"  {symbol}  {name:<20}  h8={h8_rank}  next={next_best}  {ratio}")


if __name__ == "__main__":
    main()
