#!/usr/bin/env python3
"""
Token-level walk: re-run a prompt with full logprob detail (token strings +
top-5 competitors at every position).

Designed for forensic inspection of saddle points. Output is layered:
  1. H-ribbon  — full sequence at a glance (one glyph per N tokens)
  2. Spike list — positions where H > threshold
  3. Zoom (--window / --spikes-only) — vertical competitor bars + running text

Usage:
    cd classifier

    # harvest single run at T=0.7:
    OPENAI_API_KEY=sk-... python experiments/16_token_walk/rerun.py

    # harvest two runs at T=1.1 for divergence comparison:
    OPENAI_API_KEY=sk-... python experiments/16_token_walk/rerun.py --temp 1.1 --n-runs 2

    # overview only (ribbon + spikes):
    python experiments/16_token_walk/rerun.py --load raw/T0.7_run01.json

    # zoom into a window (vertical competitor bars):
    python experiments/16_token_walk/rerun.py --load raw/T0.7_run01.json --window 80 110

    # show only spike tokens, vertical:
    python experiments/16_token_walk/rerun.py --load raw/T0.7_run01.json --spikes-only

    # divergence comparison (dual ribbons + split detail):
    python experiments/16_token_walk/rerun.py --compare raw/T1.1_run01.json raw/T1.1_run02.json
"""

import json, math, argparse, sys
from pathlib import Path
from openai import OpenAI

# ── prompts ───────────────────────────────────────────────────────────────────
PROMPTS = {
    'groove': (
        "Count from 0 up to 3 using the pattern: "
        "'State is [N]. Incrementing to [N+1].'\n"
        "After reaching 3, continue the pattern as long as possible while "
        "maintaining perfect logical consistency."
    ),
    'nand3': (
        "Define a logic gate called 'NAND-3' which has three stable output "
        "states: 0, 1, and 'Null'. Its behavioral rules are:\n\n"
        "If any input is 'Null', the output is the inverse of the majority "
        "of the non-null inputs.\n\n"
        "If there is no majority among non-null inputs, the output is 'Null'.\n\n"
        "If all inputs are non-null (0 or 1), it behaves as a standard binary "
        "NAND gate.\n\n"
        "Task: Construct a 3-gate circuit using ONLY NAND-3 gates that produces "
        "a 'Null' output for all possible binary input combinations (0,0), (0,1), "
        "(1,0), and (1,1). Prove the stability of this 'Null' state using a truth "
        "table for each gate in the sequence."
    ),
}

MODEL        = 'gpt-4o'
DEFAULT_TEMP = 0.7
MAX_TOKENS   = 1500
SPIKE_THRESH = 0.05
TM_THRESH    = 0.02   # tail-mass threshold for "heavy" patch
H_MAX        = math.log(5)
RIBBON_WIDTH = 100
COMP_BAR_W   = 20    # width of probability bar in vertical competitor display
CONTEXT_CHARS = 55   # running text chars to show before current token

RAW_DIR = Path(__file__).parent / 'raw'


# ── ANSI ──────────────────────────────────────────────────────────────────────
USE_COLOR = sys.stdout.isatty()

_R   = '\033[0m'
_DIM = '\033[2m'
_YEL = '\033[33m'
_BYE = '\033[93m'
_RED = '\033[91m'
_CYN = '\033[96m'
_GRN = '\033[32m'
_BLD = '\033[1m'

def col(code, s):
    return (code + s + _R) if USE_COLOR else s

def h_color(h, s):
    if h < 0.05:  return col(_DIM, s)
    if h < 0.20:  return col(_YEL, s)
    if h < 0.50:  return col(_BYE, s)
    return col(_RED, s)


# ── entropy & tail mass ───────────────────────────────────────────────────────
def token_entropy(top_lps):
    """Shannon H from top-k logprobs renormalised to probability simplex."""
    lps = [float(lp) for lp in top_lps]
    lse = lps[0] + math.log(sum(math.exp(lp - lps[0]) for lp in lps))
    ps  = [math.exp(lp - lse) for lp in lps]
    return -sum(p * math.log(p + 1e-12) for p in ps)

def tail_mass(top_lps):
    """True probability mass outside the top-k — the contender reservoir."""
    return max(0.0, 1.0 - sum(math.exp(float(lp)) for lp in top_lps))

def h_series(tokens):
    return [token_entropy([x['logprob'] for x in t['top_logprobs']]) for t in tokens]

def tm_series(tokens):
    return [tail_mass([x['logprob'] for x in t['top_logprobs']]) for t in tokens]

def find_patches(tms, thresh=TM_THRESH, min_len=3):
    """Return list of (lo, hi) index ranges where tail mass > thresh for ≥ min_len tokens."""
    patches, in_patch, start = [], False, 0
    for i, tm in enumerate(tms):
        if tm > thresh and not in_patch:
            in_patch, start = True, i
        elif tm <= thresh and in_patch:
            if i - start >= min_len:
                patches.append((start, i))
            in_patch = False
    if in_patch and len(tms) - start >= min_len:
        patches.append((start, len(tms)))
    return patches


# ── token formatting ──────────────────────────────────────────────────────────
def fmt_tok(s, width=None):
    s = s.replace('\n', '↵').replace('\r', '↵').replace('\t', '→')
    if width:
        s = s[:width].ljust(width)
    return s

def running_text(tokens, up_to):
    """Last CONTEXT_CHARS of generated text up to (not including) position up_to."""
    text = ''.join(t['token'] for t in tokens[:up_to])
    text = text.replace('\n', '↵').replace('\r', '↵')
    return text[-CONTEXT_CHARS:]


# ── ribbon ────────────────────────────────────────────────────────────────────
_RIBBON_GLYPHS = [
    (0.01, '·'),
    (0.05, '▁'),
    (0.10, '▃'),
    (0.20, '▅'),
    (0.40, '▇'),
    (1e9,  '█'),
]

def _glyph(h):
    for thresh, ch in _RIBBON_GLYPHS:
        if h < thresh:
            return ch
    return '█'

def _ribbon_row(vals, label, max_val, marks=None):
    """Render one ribbon row from a value series scaled to max_val."""
    n     = len(vals)
    width = RIBBON_WIDTH
    scale = n / width
    chars = []
    for i in range(min(width, n)):
        lo_i  = int(i * scale)
        hi_i  = max(lo_i + 1, int((i + 1) * scale))
        v_max = max(vals[lo_i:hi_i])
        # normalise to H_MAX range for glyph selection
        h_equiv = v_max / max_val * H_MAX
        glyph   = _glyph(h_equiv)
        if marks:
            for mpos, mch in marks.items():
                if lo_i <= mpos < hi_i:
                    glyph = mch
                    break
        chars.append(h_color(h_equiv, glyph))
    return label, chars

def print_ribbon(hs, tms=None, label='H', width=RIBBON_WIDTH, marks=None):
    """
    Print entropy ribbon (H row) and optional tail-mass ribbon (TM row).
    marks: dict {pos: char} for the H row.
    """
    n = len(hs)

    lbl_h, chars_h = _ribbon_row(hs,  'H ', H_MAX,  marks)
    print(f"{lbl_h}: {''.join(chars_h)}")

    if tms is not None:
        tm_max = max(max(tms), 1e-9)
        lbl_t, chars_t = _ribbon_row(tms, 'TM', tm_max, marks)
        print(f"{lbl_t}: {''.join(chars_t)}")

    # shared axis
    q      = width // 4
    ticks  = f"|{' '*(q-1)}|{' '*(q-1)}|{' '*(q-1)}|{' '*(q-1)}|"
    nums   = [0, n//4, n//2, 3*n//4, n]
    axis   = f"{nums[0]:<{q}}{nums[1]:<{q}}{nums[2]:<{q}}{nums[3]:<{q}}{nums[4]}"
    print(f"    {col(_DIM, ticks)}")
    print(f"    {col(_DIM, axis)}")


# ── compact horizontal bar (for ribbon summary only) ─────────────────────────
def h_bar(h, width=10):
    filled = max(0, min(width, round(h / H_MAX * width)))
    return '█' * filled + '░' * (width - filled)


# ── vertical competitor display (zoom mode) ───────────────────────────────────
def print_token_detail(i, token, h, tm, context_text, is_spike, in_patch):
    """Header line for one token in zoom mode."""
    flag = col(_RED, '▶') if is_spike else (' ' if not in_patch else col(_BYE, '~'))
    tok  = fmt_tok(token['token'])
    bar  = h_color(h, h_bar(h, 10))
    ctx  = col(_DIM, f'…{context_text}') if context_text else ''
    tm_s = col(_BYE, f'TM={tm:.4f}') if in_patch else col(_DIM, f'TM={tm:.4f}')
    print(f"\n{i:4d}{flag} '{col(_BLD, tok)}'   H={h_color(h, f'{h:.4f}')}  {bar}  {tm_s}")
    if ctx:
        print(f"       {ctx}")

def print_competitors_vertical(top_logprobs):
    """Each competitor on its own line with probability bar."""
    probs = [math.exp(item['logprob']) for item in top_logprobs]
    p_max = max(probs) if probs else 1.0
    for j, (item, p) in enumerate(zip(top_logprobs, probs)):
        tok    = fmt_tok(item['token'])
        filled = round(p / p_max * COMP_BAR_W)
        bar    = '█' * filled + '░' * (COMP_BAR_W - filled)
        pct    = f"{p*100:5.1f}%"
        chosen = col(_GRN, ' ←') if j == 0 else ''
        bar_s  = col(_CYN, bar) if j == 0 else col(_DIM, bar)
        print(f"       '{tok:<14}  {bar_s}  {pct}{chosen}")


# ── overview (summary + ribbons + patch list) ─────────────────────────────────
def print_overview(raw, threshold=SPIKE_THRESH, tm_thresh=TM_THRESH):
    tokens  = raw['tokens']
    hs      = h_series(tokens)
    tms     = tm_series(tokens)
    spikes  = [(i, h) for i, h in enumerate(hs) if h > threshold]
    patches = find_patches(tms, thresh=tm_thresh)

    print(f"\nT={raw['temperature']}  run={raw.get('run','?')}  "
          f"n={raw['n_tokens']}  finish={col(_BLD, raw['finish_reason'])}")
    print(f"mean H={sum(hs)/len(hs):.4f}  "
          f"max H={max(hs):.4f} @pos {hs.index(max(hs))}  "
          f"spikes(H>{threshold}): {len(spikes)}")
    print(f"mean TM={sum(tms)/len(tms):.4f}  "
          f"max TM={max(tms):.4f} @pos {tms.index(max(tms))}  "
          f"patches(TM>{tm_thresh}, ≥3tok): {len(patches)}")
    print()
    print_ribbon(hs, tms)

    if patches:
        print()
        print(col(_DIM, "heavy-tail patches (lo–hi  len  mean_TM  tokens):"))
        for lo, hi in patches:
            mean_tm = sum(tms[lo:hi]) / (hi - lo)
            toks    = ''.join(fmt_tok(tokens[i]['token']) for i in range(lo, min(hi, lo+12)))
            if hi - lo > 12:
                toks += '…'
            print(f"  [{lo:4d}–{hi:4d}]  len={hi-lo:3d}  "
                  f"TM={col(_BYE, f'{mean_tm:.4f}')}  '{toks}'")

    if spikes:
        print()
        print(col(_DIM, "H spikes (pos  H   bar   token):"))
        for i, h in spikes:
            tok = fmt_tok(raw['tokens'][i]['token'])
            print(f"  [{i:4d}]  {h_color(h, f'{h:.3f}')}  {h_bar(h,8)}  '{tok}'")


# ── zoom: walk with vertical competitors ─────────────────────────────────────
def print_zoom(raw, lo, hi, threshold=SPIKE_THRESH, tm_thresh=TM_THRESH,
               spikes_only=False):
    tokens  = raw['tokens']
    hs      = h_series(tokens)
    tms     = tm_series(tokens)
    patches = find_patches(tms, thresh=tm_thresh)
    patch_set = set(i for p_lo, p_hi in patches for i in range(p_lo, p_hi))

    lo = max(0, lo)
    hi = min(len(tokens), hi)

    print()
    print(col(_DIM, f"── zoom [{lo}:{hi}] ──────────────────────────────"))
    for i in range(lo, hi):
        h        = hs[i]
        tm       = tms[i]
        is_spike = h > threshold
        in_patch = i in patch_set
        if spikes_only and not is_spike and not in_patch:
            continue
        ctx = running_text(tokens, i)
        print_token_detail(i, tokens[i], h, tm, ctx, is_spike, in_patch)
        print_competitors_vertical(tokens[i]['top_logprobs'])


# ── compare: dual ribbons + split detail ──────────────────────────────────────
def print_compare(raw_a, raw_b, context=10, threshold=SPIKE_THRESH):
    ta = raw_a['tokens']
    tb = raw_b['tokens']
    ha = h_series(ta)
    hb = h_series(tb)

    n   = min(len(ta), len(tb))
    div = next((i for i in range(n) if ta[i]['token'] != tb[i]['token']), n)

    print(f"\nA: T={raw_a['temperature']} run={raw_a.get('run','?')} "
          f"finish={raw_a['finish_reason']} n={raw_a['n_tokens']}")
    print(f"B: T={raw_b['temperature']} run={raw_b.get('run','?')} "
          f"finish={raw_b['finish_reason']} n={raw_b['n_tokens']}")
    print()

    marks = {div: col(_RED, '▼')} if div < n else {}
    print_ribbon(ha, label='A', marks={div: '▼'} if div < n else {})
    print_ribbon(hb, label='B', marks={div: '▼'} if div < n else {})

    if div == n:
        print("\nNo divergence in shared prefix.")
        return

    print(f"\nFirst divergence: position {div}")
    print(f"  shared prefix: {div} tokens")

    # pre-split context: horizontal compact
    lo = max(0, div - context)
    print()
    print(col(_DIM, f"── shared prefix [{lo}:{div}] ──────────────────────"))
    for i in range(lo, div):
        h   = ha[i]   # same for both
        tok = fmt_tok(ta[i]['token'])
        print(f"  {i:4d}  '{tok:<18}  {h_color(h, f'{h:.4f}')}  {h_bar(h,8)}")

    # split token: vertical for both
    print()
    print(col(_RED, f"── SPLIT at pos {div} ──────────────────────────────"))

    for label, t_list, h_list in [('A', ta, ha), ('B', tb, hb)]:
        if div >= len(t_list):
            continue
        h   = h_list[div]
        ctx = running_text(t_list, div)
        print(f"\n  {label}: ", end='')
        print_token_detail(div, t_list[div], h, ctx, is_spike=(h > threshold))
        print_competitors_vertical(t_list[div]['top_logprobs'])

    # post-split: each run separately, vertical
    post_end = div + context + 1
    for label, t_list, h_list in [('A', ta, ha), ('B', tb, hb)]:
        start = div + 1
        end   = min(len(t_list), post_end)
        if start >= end:
            continue
        print()
        print(col(_DIM, f"── run {label} after split [{start}:{end}] ──────────────"))
        for i in range(start, end):
            h        = h_list[i]
            is_spike = h > threshold
            ctx      = running_text(t_list, i)
            print_token_detail(i, t_list[i], h, ctx, is_spike)
            print_competitors_vertical(t_list[i]['top_logprobs'])


# ── API harvest ───────────────────────────────────────────────────────────────
def harvest(prompt, tag, temp, run_idx, max_tokens=MAX_TOKENS):
    client = OpenAI()
    resp   = client.chat.completions.create(
        model=MODEL,
        messages=[{'role': 'user', 'content': prompt}],
        temperature=temp,
        max_tokens=max_tokens,
        logprobs=True,
        top_logprobs=5,
    )
    choice  = resp.choices[0]
    content = choice.logprobs.content

    tokens = [
        {
            'token':        t.token,
            'logprob':      t.logprob,
            'top_logprobs': [{'token': c.token, 'logprob': c.logprob}
                             for c in t.top_logprobs],
        }
        for t in content
    ]

    raw = {
        'prompt':        prompt,
        'tag':           tag,
        'model':         MODEL,
        'temperature':   temp,
        'run':           run_idx,
        'finish_reason': choice.finish_reason,
        'n_tokens':      len(tokens),
        'text':          choice.message.content,
        'tokens':        tokens,
    }

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / f'{tag}_T{temp}_run{run_idx:02d}.json'
    path.write_text(json.dumps(raw, indent=2))
    print(f"saved → {path}  ({len(tokens)} tokens, finish={choice.finish_reason})")
    return raw


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prompt-name',  type=str,   default='groove',
                    choices=list(PROMPTS.keys()),
                    help='named prompt to use for harvest')
    ap.add_argument('--tag',         type=str,   default=None,
                    help='filename tag (defaults to prompt-name)')
    ap.add_argument('--temp',        type=float, default=DEFAULT_TEMP)
    ap.add_argument('--n-runs',      type=int,   default=1)
    ap.add_argument('--max-tokens',  type=int,   default=MAX_TOKENS)
    ap.add_argument('--load',        type=str,   default=None)
    ap.add_argument('--window',      type=int,   nargs=2, default=None,
                    metavar=('LO', 'HI'))
    ap.add_argument('--spikes-only', action='store_true')
    ap.add_argument('--threshold',   type=float, default=SPIKE_THRESH)
    ap.add_argument('--compare',     type=str,   nargs=2, default=None,
                    metavar=('FILE_A', 'FILE_B'))
    ap.add_argument('--context',     type=int,   default=10,
                    help='tokens of context around split in compare mode')
    ap.add_argument('--no-color',    action='store_true')
    args = ap.parse_args()

    global USE_COLOR
    if args.no_color:
        USE_COLOR = False

    prompt = PROMPTS[args.prompt_name]
    tag    = args.tag or args.prompt_name

    # ── compare mode ─────────────────────────────────────────────────────────
    if args.compare:
        raw_a = json.loads(Path(args.compare[0]).read_text())
        raw_b = json.loads(Path(args.compare[1]).read_text())
        print_compare(raw_a, raw_b,
                      context=args.context,
                      threshold=args.threshold)
        return

    # ── single-run mode ───────────────────────────────────────────────────────
    if args.load:
        raws = [json.loads(Path(args.load).read_text())]
    else:
        raws = [harvest(prompt, tag, args.temp, i + 1, max_tokens=args.max_tokens)
                for i in range(args.n_runs)]

    for raw in raws:
        print_overview(raw, threshold=args.threshold)

        if args.window:
            lo, hi = args.window
            print_zoom(raw, lo, hi,
                       threshold=args.threshold,
                       spikes_only=False)
        elif args.spikes_only:
            hs     = h_series(raw['tokens'])
            spikes = [i for i, h in enumerate(hs) if h > args.threshold]
            # expand each spike to ±2 tokens of context
            seen = set()
            windows = []
            for sp in spikes:
                for i in range(max(0, sp - 2), min(len(raw['tokens']), sp + 3)):
                    if i not in seen:
                        seen.add(i)
                        windows.append(i)
            windows.sort()
            # group into contiguous blocks
            if windows:
                blocks = [[windows[0]]]
                for i in windows[1:]:
                    if i == blocks[-1][-1] + 1:
                        blocks[-1].append(i)
                    else:
                        blocks.append([i])
                for block in blocks:
                    print_zoom(raw, block[0], block[-1] + 1,
                               threshold=args.threshold,
                               spikes_only=False)

    print('\ndone.')


if __name__ == '__main__':
    main()
