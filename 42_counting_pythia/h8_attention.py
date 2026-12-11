#!/usr/bin/env python3
"""
h8_attention.py — Exp 42: QK attention pattern of L10h8 at 410M.

For carry vs plain positions, what does h8 attend to from pred_pos?
Discriminates:
  H1 (boundary detector): peak on the last digit token (e.g. '9' in C:9)
  H2 (state transport):   peak on a structural/delimiter token regardless of digit
  H3 (feedforward):       diffuse attention, no sharpenable peak
"""

import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoTokenizer, GPTNeoXForCausalLM

CKPT  = Path("/mnt/d/cognitive-architecture/32_strata_gates_checkpoints/pythia-410m/step143000")
LAYER = 10
HEAD  = 8

# carry prompt: '9' is the key boundary digit
# plain prompt: '5' is the current digit, no carry
PROMPTS = [
    ("plain_L0",    "C:1, C:2, C:3, C:4, C:5, C:",           "6"),
    ("carry_L0",    "C:6, C:7, C:8, C:9, C:",                "10"),
    ("plain_L1",    "A:1, B:2, A:3, B:4, A:5, B:",           "6"),
    ("carry_L1",    "A:6, B:7, A:8, B:9, A:",                "10"),
    ("plain_state", "State is 5. Incrementing to 6. State is 6. Incrementing to", "7"),
    ("carry_state", "State is 7. Incrementing to 8. State is 8. Incrementing to", "9"),
    ("carry_state_deep", "State is 8. Incrementing to 9. State is 9. Incrementing to", "10"),
]


def resolve_target(prefix, expected_str, tokenizer):
    prefix_ids = tokenizer(prefix)["input_ids"]
    full_ids   = tokenizer(prefix + expected_str)["input_ids"]
    return tokenizer(prefix + expected_str)["input_ids"][len(prefix_ids)], prefix_ids


@torch.no_grad()
def run(prompt_name, prefix_ids, target_id, model, tokenizer, device):
    id_t     = torch.tensor(prefix_ids, dtype=torch.long).unsqueeze(0).to(device)
    pred_pos = len(prefix_ids) - 1

    out = model(id_t, output_attentions=True)

    attn = out.attentions[LAYER][0, HEAD, pred_pos, :].float().cpu()  # (seq_len,)

    # top-5 attended positions
    top_vals, top_pos = torch.topk(attn, min(5, len(attn)))

    # decode each token in the sequence for context
    tokens = [tokenizer.decode([i]) for i in prefix_ids]

    print(f"\n{'─'*60}")
    print(f"  {prompt_name}")
    print(f"  sequence: {repr(''.join(tokens)[-60:])}")
    print(f"  pred_pos={pred_pos}  target={repr(tokenizer.decode([target_id]))}"
          f"  seq_len={len(prefix_ids)}")
    print(f"  uniform baseline = {1/len(prefix_ids):.3f}")
    print(f"\n  top-5 attended positions (from pred_pos={pred_pos}):")
    for pos, val in zip(top_pos.tolist(), top_vals.tolist()):
        tok = repr(tokens[pos])
        relative = pos - pred_pos
        print(f"    pos {pos:3d}  ({relative:+3d})  {tok:<12}  attn={val:.4f}")

    # attention on the last digit token specifically
    # find it: search backwards for a digit token before pred_pos
    digit_pos = None
    for p in range(pred_pos - 1, -1, -1):
        if tokens[p].strip().isdigit():
            digit_pos = p
            break
    if digit_pos is not None:
        print(f"\n  last digit token: pos {digit_pos}  {repr(tokens[digit_pos])}"
              f"  attn={attn[digit_pos]:.4f}")

    # attention on delimiter/structural tokens
    colon_positions = [p for p, t in enumerate(tokens) if t == ':']
    comma_positions = [p for p, t in enumerate(tokens) if t == ',']
    if colon_positions:
        last_colon = colon_positions[-1]
        print(f"  last ':' token:   pos {last_colon}  attn={attn[last_colon]:.4f}")
    if comma_positions:
        last_comma = comma_positions[-1]
        print(f"  last ',' token:   pos {last_comma}  attn={attn[last_comma]:.4f}")

    return attn


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  layer={LAYER}  head={HEAD}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(CKPT))
    model     = GPTNeoXForCausalLM.from_pretrained(
        str(CKPT), torch_dtype=torch.float16,
        attn_implementation="eager").eval().to(device)

    print(f"\n{'='*60}")
    print(f"  L{LAYER}h{HEAD} attention weights at pred_pos")
    print(f"  H1 (boundary): peak on last digit token")
    print(f"  H2 (transport): peak on delimiter/structural token")
    print(f"  H3 (feedforward): diffuse, no clear peak")

    for name, prefix, expected_str in PROMPTS:
        target_id, prefix_ids = resolve_target(prefix, expected_str, tokenizer)
        run(name, prefix_ids, target_id, model, tokenizer, device)


if __name__ == "__main__":
    main()
