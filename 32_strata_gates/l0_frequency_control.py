#!/usr/bin/env python3
"""
l0_frequency_control.py — Does switchboard membership track frequency or context-neutrality?

Opus null: high-frequency tokens get hammered flat by gradient updates across all contexts.
"Frequent" and "context-neutral" predict the same token list. Need Spearman ρ between
frequency rank and switchboard rank before the function-word migration story is load-bearing.

Frequency proxy: log P(token | BOS) from a single forward pass at step143000.
This is the model's learned unigram prior — dominated by corpus frequency.

Tests:
  T1 — Spearman ρ(freq_rank, cross_dist_rank) across full vocabulary.
       If ρ > 0.7: switchboard is just frequency, deep story dissolves.
       If ρ < 0.5: context-neutrality is doing independent work.

  T2 — Migration analysis: tokens that enter the switchboard between step4000 and
       step143000. Are they the highest-frequency tokens, or do they have above-average
       context-neutrality controlling for frequency?
       Operationalized: median frequency rank of migrants vs non-migrants.

  T3 — Within-zone frequency distribution.
       Do switchboard / middle / interior zones have distinct frequency profiles?
       KS test between switchboard freq ranks and interior freq ranks.

Output: results/frequency_control.json + printed report.
"""
import json
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from transformers import AutoTokenizer, GPTNeoXForCausalLM

CKPT_DIR  = Path(__file__).parent / "checkpoints" / "pythia-70m"
RESULTS   = Path(__file__).parent / "results"
GEO_4K    = RESULTS / "token_geography_step4000.json"
GEO_143K  = RESULTS / "token_geography_step143000.json"


def get_log_freq(step="step143000"):
    """
    Single forward pass with BOS token → log P(next token | start of sequence).
    This is the model's learned unigram prior, dominated by corpus frequency.
    No GPU needed for 70M model.
    """
    path = CKPT_DIR / step
    print(f"Loading {step} for frequency pass...", flush=True)
    m   = GPTNeoXForCausalLM.from_pretrained(str(path), torch_dtype=torch.float32)
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")

    bos_id = tok.bos_token_id if tok.bos_token_id is not None else 0
    inp    = torch.tensor([[bos_id]])

    m.eval()
    with torch.no_grad():
        out = m(inp)

    logits   = out.logits[0, -1, :]          # (V,) logits for next token after BOS
    log_freq = torch.log_softmax(logits, dim=-1).numpy()
    del m
    print(f"  Vocab size: {len(log_freq)}", flush=True)
    return log_freq


def load_geo(path):
    with open(path) as f:
        records = json.load(f)
    return {r['id']: r for r in records}


def spearman(x, y):
    r, p = stats.spearmanr(x, y)
    return float(r), float(p)


def ks_test(a, b):
    stat, p = stats.ks_2samp(a, b)
    return float(stat), float(p)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)

    log_freq = get_log_freq("step143000")
    V        = len(log_freq)

    # Frequency rank: rank 1 = most frequent (highest log_freq)
    freq_rank = stats.rankdata(-log_freq)   # negate so rank 1 = highest freq

    geo4k  = load_geo(GEO_4K)
    geo143 = load_geo(GEO_143K)

    # Only tokens present in both (should be all V)
    ids = sorted(set(geo143.keys()) & set(range(V)))

    cross_dist_143 = np.array([geo143[i]['cross_dist'] or np.nan for i in ids])
    cross_dist_4k  = np.array([geo4k[i]['cross_dist']  or np.nan for i in ids])
    freq_ranks     = freq_rank[ids]
    log_freqs      = log_freq[ids]

    # Cross-dist rank: rank 1 = lowest cross_dist = most switchboard-like
    valid = np.isfinite(cross_dist_143) & np.isfinite(freq_ranks)
    cd_rank_143 = stats.rankdata(cross_dist_143[valid])   # rank 1 = lowest = most boundary

    # ── T1: global Spearman ρ ─────────────────────────────────────────────────
    rho, p_rho = spearman(freq_ranks[valid], cd_rank_143)
    print(f"\nT1 — Global Spearman ρ(freq_rank, cross_dist_rank): {rho:+.3f}  p={p_rho:.2e}")
    print(f"     Interpretation: {'frequency confound strong' if abs(rho) > 0.7 else 'frequency confound moderate' if abs(rho) > 0.5 else 'frequency confound weak — context-neutrality does independent work'}")

    # ── T2: migration analysis ────────────────────────────────────────────────
    # Migrant = switchboard at step143k but NOT switchboard at step4k
    zone_143 = {i: geo143[i]['zone'] for i in ids}
    zone_4k  = {i: geo4k[i]['zone']  for i in ids}

    migrants    = [i for i in ids if zone_143[i] == 'switchboard' and zone_4k[i] != 'switchboard']
    non_migrants_sw = [i for i in ids if zone_143[i] == 'switchboard' and zone_4k[i] == 'switchboard']
    stable_int  = [i for i in ids if zone_143[i] == 'interior'    and zone_4k[i] == 'interior']

    migrant_freqs     = freq_rank[migrants]
    non_migrant_freqs = freq_rank[non_migrants_sw]
    stable_int_freqs  = freq_rank[stable_int]

    print(f"\nT2 — Migration analysis")
    print(f"     Migrants (new switchboard at 143k): n={len(migrants)}")
    print(f"     Stable switchboard (both steps):    n={len(non_migrants_sw)}")
    print(f"     Stable interior:                    n={len(stable_int)}")
    if migrants:
        print(f"     Median freq rank — migrants={np.median(migrant_freqs):.0f}"
              f"  stable_sw={np.median(non_migrant_freqs):.0f}"
              f"  stable_int={np.median(stable_int_freqs):.0f}")
        ks_mig_vs_sw,  p_mig_sw  = ks_test(migrant_freqs, non_migrant_freqs)
        ks_mig_vs_int, p_mig_int = ks_test(migrant_freqs, stable_int_freqs)
        print(f"     KS(migrants vs stable_sw):  D={ks_mig_vs_sw:.3f}  p={p_mig_sw:.3e}")
        print(f"     KS(migrants vs stable_int): D={ks_mig_vs_int:.3f}  p={p_mig_int:.3e}")

        # Show migrant tokens sorted by frequency
        migrant_data = sorted(migrants, key=lambda i: freq_rank[i])
        print(f"     Most frequent migrants (top 30):")
        for i in migrant_data[:30]:
            r = geo143[i]
            print(f"       [{i:>6}] {repr(r['string']):<28}"
                  f"  freq_rank={freq_rank[i]:.0f}"
                  f"  cross_dist={r['cross_dist']:.4f}")

    # ── T3: within-zone frequency distributions ───────────────────────────────
    sw_ids  = [i for i in ids if zone_143[i] == 'switchboard' and np.isfinite(freq_rank[i])]
    int_ids = [i for i in ids if zone_143[i] == 'interior'    and np.isfinite(freq_rank[i])]
    mid_ids = [i for i in ids if zone_143[i] == 'middle'      and np.isfinite(freq_rank[i])]

    sw_fr   = freq_rank[sw_ids]
    int_fr  = freq_rank[int_ids]
    mid_fr  = freq_rank[mid_ids]

    ks_sw_int, p_sw_int = ks_test(sw_fr, int_fr)
    print(f"\nT3 — Within-zone frequency distributions")
    print(f"     Switchboard (n={len(sw_ids)}):  median freq_rank={np.median(sw_fr):.0f}"
          f"  mean={np.mean(sw_fr):.0f}")
    print(f"     Middle     (n={len(mid_ids)}): median freq_rank={np.median(mid_fr):.0f}"
          f"  mean={np.mean(mid_fr):.0f}")
    print(f"     Interior   (n={len(int_ids)}):  median freq_rank={np.median(int_fr):.0f}"
          f"  mean={np.mean(int_fr):.0f}")
    print(f"     KS(switchboard vs interior): D={ks_sw_int:.3f}  p={p_sw_int:.3e}")

    # ── Save ─────────────────────────────────────────────────────────────────
    out = dict(
        T1 = dict(spearman_rho=rho, p=p_rho),
        T2 = dict(
            n_migrants       = len(migrants),
            n_stable_sw      = len(non_migrants_sw),
            n_stable_int     = len(stable_int),
            median_freq_rank = dict(
                migrants   = float(np.median(migrant_freqs))   if migrants    else None,
                stable_sw  = float(np.median(non_migrant_freqs)) if non_migrants_sw else None,
                stable_int = float(np.median(stable_int_freqs))  if stable_int else None,
            ),
            ks_migrants_vs_stable_sw  = dict(D=ks_mig_vs_sw,  p=p_mig_sw)  if migrants else None,
            ks_migrants_vs_stable_int = dict(D=ks_mig_vs_int, p=p_mig_int) if migrants else None,
        ),
        T3 = dict(
            median_freq_rank = dict(
                switchboard = float(np.median(sw_fr)),
                middle      = float(np.median(mid_fr)),
                interior    = float(np.median(int_fr)),
            ),
            ks_switchboard_vs_interior = dict(D=ks_sw_int, p=p_sw_int),
        ),
    )
    out_path = RESULTS / "frequency_control.json"
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
