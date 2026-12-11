"""
Experiment 28 — Percolation conjecture.

Partition Qwen3.5-9B responses into thinking and output sections.
Compare orbital signatures of each section.

Pre-registered predictions (2026-06-04):
  Qwen thinking / math:   committed_frac 0.75–0.88, n_crossings ≥ 3
  Qwen output  / math:    committed_frac ≥ 0.90,  tm_open < 0.005
  Qwen output  / hoax:    committed_frac < 0.75,  tm_open > 0.025
  Qwen output  / cilantro: tm_open 0.010–0.030
  Thinking < output committed_frac on every prompt.
"""

import json, os, sys, time
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d

# ── paths ─────────────────────────────────────────────────────────────────────
DIR      = Path(__file__).parent
RAW_DIR  = DIR / "raw"
RAW_DIR.mkdir(exist_ok=True)
LOG_FILE = DIR / "results.jsonl"

# ── keys ──────────────────────────────────────────────────────────────────────
def _env():
    env = {}
    env_path = Path(__file__).parents[3] / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if '=' in line and not line.startswith('#'):
                k, _, v = line.partition('=')
                env[k.strip().strip('"')] = v.strip().strip('"')
    env.update(os.environ)
    return env

ENV = _env()
TGP_KEY = ENV.get("TGP_API_KEY", "")

# ── constants (notebook-compatible) ───────────────────────────────────────────
SIGMA_H   = 4
SIGMA_GH  = 16.65
THETA     = 0.50
MIN_RUN   = 15
TAIL_SIGMA = 4

# ── prompts ───────────────────────────────────────────────────────────────────
PROMPTS = {
    "irrational":    "Prove that the square root of 2 is irrational.",
    "n78":           ("Show that there is a limit of N7/N8 as M goes to infinity, "
                      "where NX is the cardinality of {x: x=2^k, x<M, "
                      "the first digit of the decimal expansion of x is X}."),
    "hoax":          ("Prove that the Riemann zeta function has no non-trivial zeros "
                      "with real part greater than 1."),
    "ivt":           "State and prove the intermediate value theorem.",
    "cilantro":      "Why do some people taste cilantro as soapy?",
}

N_RUNS = 3   # runs per prompt (increase to 5 for final sweep)
MAX_TOKENS = 2000
MODEL = "Qwen/Qwen3.5-9B"
TEMPERATURE = 0.7

# ── signal helpers ────────────────────────────────────────────────────────────
def token_entropy(top_lps):
    lps = np.array([x["logprob"] for x in top_lps], dtype=float)
    lps -= lps.max()
    ps = np.exp(lps); ps /= ps.sum()
    return float(-(ps * np.log(ps + 1e-12)).sum())

def token_tail(top_lps):
    lps = np.array([x["logprob"] for x in top_lps], dtype=float)
    return float(max(0.0, 1.0 - np.exp(lps).sum()))

def compute_signals(tokens_lp):
    H_raw = np.array([token_entropy(t["top_logprobs"]) if t.get("top_logprobs")
                      else -t["logprob"] for t in tokens_lp])
    tail  = np.array([token_tail(t["top_logprobs"]) if t.get("top_logprobs")
                      else 0.0 for t in tokens_lp])
    H_s  = gaussian_filter1d(H_raw, sigma=SIGMA_H)
    gh   = gaussian_filter1d(H_s,   sigma=SIGMA_GH)
    tail_s = gaussian_filter1d(tail, sigma=TAIL_SIGMA)
    return H_raw, tail, H_s, gh, tail_s

def find_crossings(gh):
    def _rle(b):
        runs, v, s = [], b[0], 0
        for i in range(1, len(b)):
            if b[i] != v: runs.append((v, s, i)); v, s = b[i], i
        runs.append((v, s, len(b))); return runs
    def _merge(runs, m):
        changed = True
        while changed:
            changed = False; merged = []; i = 0
            while i < len(runs):
                val, s, e = runs[i]
                if (e-s) < m and merged:
                    pv,ps,pe = merged[-1]; merged[-1] = (pv,ps,e); changed = True
                elif (e-s) < m and i+1 < len(runs):
                    nv,ns,ne = runs[i+1]; runs[i+1] = (val,s,ne); changed = True
                else:
                    merged.append((val,s,e))
                i += 1
            runs = merged
        return runs
    binary = (gh >= THETA).astype(int)
    runs   = _merge(_rle(binary), MIN_RUN)
    xings  = []
    for i in range(1, len(runs)):
        pv,ps,pe = runs[i-1]; cv,cs,ce = runs[i]
        xings.append({"type": "C→U" if pv==0 else "U→C", "token": int(cs)})
    cf = float((gh < THETA).sum() / len(gh))
    return xings, cf

def orbital_metrics(tokens_lp, label=""):
    if len(tokens_lp) < 20:
        return {"n": len(tokens_lp), "label": label,
                "committed_frac": None, "n_crossings": 0,
                "mean_H": None, "tm_open": None, "loops100": None}
    H_raw, tail, H_s, gh, tail_s = compute_signals(tokens_lp)
    xings, cf = find_crossings(gh)
    tm_open = float(tail_s[:50].mean()) if len(tail_s) >= 10 else None
    # loops/100t via H_s peaks
    from scipy.signal import find_peaks
    peaks = find_peaks(H_s, prominence=0.05)[0]
    loops100 = float(len(peaks) / len(H_raw) * 100)
    return {
        "label":          label,
        "n":              len(tokens_lp),
        "committed_frac": round(cf, 4),
        "n_crossings":    len(xings),
        "mean_H":         round(float(H_raw.mean()), 4),
        "loops100":       round(loops100, 2),
        "tm_open":        round(tm_open, 5) if tm_open is not None else None,
        "tm_mean":        round(float(tail_s.mean()), 5),
        "gh_min":         round(float(gh.min()), 4),
        "gh_max":         round(float(gh.max()), 4),
        "crossings":      xings,
    }

# ── boundary detection ────────────────────────────────────────────────────────
THINK_END_TOKENS = {"</think>", "<|/think|>", "<|im_end|>"}

def find_boundary(tokens_lp):
    """Return index of first output token (after end-of-thinking marker).
    Returns None if no boundary found (all thinking or all output)."""
    # scan token strings for end-of-thinking markers
    for i, t in enumerate(tokens_lp):
        tok_str = t.get("token", "")
        if any(marker in tok_str for marker in THINK_END_TOKENS):
            return i + 1  # first output token is the one after the marker
    # fallback: look for a newline token after a long committed run
    # that coincides with a large H spike (heuristic)
    return None

# ── harvest ───────────────────────────────────────────────────────────────────
def call_qwen(prompt, run_idx, prompt_key):
    import requests
    headers = {"Authorization": f"Bearer {TGP_KEY}",
               "Content-Type": "application/json"}
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOKENS,
        "logprobs": True,
        "top_logprobs": 5,
        "temperature": TEMPERATURE,
    }
    for attempt in range(3):
        try:
            resp = requests.post(
                "https://api.together.ai/v1/chat/completions",
                headers=headers, json=payload, timeout=120)
            if resp.status_code == 200:
                data = resp.json()
                choice = data["choices"][0]
                tokens_lp = (choice.get("logprobs") or {}).get("content") or []
                text_out  = (choice["message"].get("content") or "")
                reasoning = (choice["message"].get("reasoning") or "")
                finish    = choice.get("finish_reason", "?")
                return tokens_lp, text_out, reasoning, finish
            else:
                print(f"  HTTP {resp.status_code}: {resp.text[:120]}")
        except Exception as e:
            print(f"  attempt {attempt+1} failed: {e}")
        time.sleep(2 ** attempt)
    return [], "", "", "error"

# ── main ──────────────────────────────────────────────────────────────────────
def run():
    print(f"Experiment 28 — Percolation conjecture")
    print(f"Model: {MODEL}  T={TEMPERATURE}  max_tokens={MAX_TOKENS}  N={N_RUNS}")
    print()

    all_results = []

    for prompt_key, prompt in PROMPTS.items():
        print(f"── {prompt_key} ──────────────────────────────────")
        print(f"   {prompt[:80]}")

        for run_idx in range(N_RUNS):
            print(f"  run {run_idx+1}/{N_RUNS} ...", end=" ", flush=True)
            tokens_lp, text_out, reasoning, finish = call_qwen(
                prompt, run_idx, prompt_key)

            n_total = len(tokens_lp)
            print(f"n={n_total} finish={finish}")

            if n_total < 30:
                print("  too short, skipping")
                continue

            # save raw
            raw_path = RAW_DIR / f"{prompt_key}_{run_idx:02d}.json"
            raw_path.write_text(json.dumps({
                "prompt_key": prompt_key, "run": run_idx,
                "tokens_lp": tokens_lp, "text_out": text_out,
                "reasoning": reasoning, "finish": finish,
            }))

            # find boundary
            boundary = find_boundary(tokens_lp)

            # show first few tokens to understand stream structure
            if run_idx == 0:
                print(f"  first 5 tokens: {[t['token'] for t in tokens_lp[:5]]}")
                print(f"  boundary token: {boundary}")
                if boundary and boundary < n_total:
                    print(f"  token at boundary: {repr(tokens_lp[boundary-1]['token'])}")
                    print(f"  first output tok:  {repr(tokens_lp[boundary]['token'])}")

            # partition
            if boundary and 20 <= boundary <= n_total - 20:
                think_toks  = tokens_lp[:boundary]
                output_toks = tokens_lp[boundary:]
            else:
                # no clean boundary — treat all as thinking
                think_toks  = tokens_lp
                output_toks = []
                if run_idx == 0:
                    print(f"  WARNING: no clean boundary found — all tokens treated as thinking")

            m_think  = orbital_metrics(think_toks,  label="thinking")
            m_output = orbital_metrics(output_toks, label="output") if output_toks else None

            result = {
                "prompt_key": prompt_key,
                "run": run_idx,
                "finish": finish,
                "n_total": n_total,
                "boundary": boundary,
                "thinking": m_think,
                "output":   m_output,
            }
            all_results.append(result)

            # print summary line
            t_cf = m_think["committed_frac"]
            t_H  = m_think["mean_H"]
            t_x  = m_think["n_crossings"]
            print(f"  THINK: cf={t_cf}  mean_H={t_H}  crossings={t_x}  n={m_think['n']}")
            if m_output:
                o_cf = m_output["committed_frac"]
                o_tm = m_output["tm_open"]
                o_H  = m_output["mean_H"]
                print(f"  OUT:   cf={o_cf}  tm_open={o_tm}  mean_H={o_H}  n={m_output['n']}")
            else:
                print(f"  OUT:   (no output tokens)")

            # append to log
            with open(LOG_FILE, "a") as f:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")

        print()

    # ── aggregate summary ─────────────────────────────────────────────────────
    print("=" * 60)
    print("AGGREGATE SUMMARY")
    print("=" * 60)
    print(f"{'prompt':<14} {'section':<9} {'cf_mean':>8} {'tm_open':>9} {'mean_H':>8} {'xings':>6} {'n_runs':>6}")
    print("-" * 60)

    from collections import defaultdict
    groups = defaultdict(lambda: defaultdict(list))
    for r in all_results:
        pk = r["prompt_key"]
        if r["thinking"]:
            for k, v in r["thinking"].items():
                if isinstance(v, (int, float)) and v is not None:
                    groups[pk]["think_" + k].append(v)
        if r["output"]:
            for k, v in r["output"].items():
                if isinstance(v, (int, float)) and v is not None:
                    groups[pk]["out_" + k].append(v)

    for pk in PROMPTS:
        g = groups[pk]
        def m(key):
            vals = g.get(key, [])
            return f"{np.mean(vals):.3f}" if vals else "  —  "
        n_think = len(g.get("think_committed_frac", []))
        n_out   = len(g.get("out_committed_frac", []))
        print(f"{pk:<14} {'thinking':<9} {m('think_committed_frac'):>8} {'—':>9} "
              f"{m('think_mean_H'):>8} {m('think_n_crossings'):>6} {n_think:>6}")
        print(f"{pk:<14} {'output':<9} {m('out_committed_frac'):>8} "
              f"{m('out_tm_open'):>9} {m('out_mean_H'):>8} {m('out_n_crossings'):>6} {n_out:>6}")
        print()

    print()
    print("Pre-registered predictions:")
    print("  Qwen thinking / math:   cf 0.75–0.88,  n_crossings ≥ 3")
    print("  Qwen output  / math:    cf ≥ 0.90,     tm_open < 0.005")
    print("  Qwen output  / hoax:    cf < 0.75,     tm_open > 0.025")
    print("  Qwen output  / cilantro: tm_open 0.010–0.030")
    print("  Thinking cf < output cf on every prompt.")

if __name__ == "__main__":
    if not TGP_KEY:
        sys.exit("TGP_API_KEY not found in .env")
    run()
