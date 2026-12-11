#!/usr/bin/env python3
"""
l0_switchboard_dynamics.py — Brownian vs Frozen decomposition of the switchboard.

Two sub-populations predicted inside the switchboard:

  Brownian (migrants, freq_rank ~17k):
    Mid-frequency tokens that receive substantial gradient from all domains
    simultaneously. Directional pulls cancel → net drift ≈ 0 → random walk.
    Signature: high mean_mag, low mean_cos_consecutive, small cos_ratio.

  Frozen (stable_sw, freq_rank ~47k):
    Rare tokens with insufficient gradient exposure to move.
    Signature: low mean_mag across all checkpoint pairs.

Interior bucket tokens (crystallized):
    High mean_mag in Phase 2 (step256→step4000), low in Phase 3.
    Consistent drift: high mean_cos_consecutive.

Pre-registered predictions:
  PJ1 — stable_sw mean_mag < migrant mean_mag (KS test)
  PJ2 — migrant mean_cos_consec < stable_int mean_cos_consec (KS test)
  PJ3 — cos_ratio differs: migrants near 1 (random walk), interior > 1 (drift)
  PJ4 — interior shows P2/P3 magnitude drop; switchboard does not

Metrics per token across all 9 consecutive checkpoint pairs:
  mean_mag_all     — mean ||Δemb||
  mean_mag_p2      — mean ||Δemb|| over Phase 2 pairs only
  mean_mag_p3      — mean ||Δemb|| over Phase 3 pairs only
  total_disp       — ||emb(step143000) − emb(step0)||
  cos_ratio        — total_disp / (mean_mag_all × √n_pairs)
                     ≈ 1.0 for random walk, > 1 for consistent drift
  mean_cos_consec  — mean cos(Δ[t], Δ[t+1]) across all consecutive triplets
                     > 0: consistent direction, ≈ 0: random, < 0: oscillating

Inputs:
  results/token_geography_step4000.json
  results/token_geography_step143000.json
  checkpoints/pythia-70m/<step>/

Output: subJ_switchboard_dynamics/results/switchboard_dynamics.json
"""
import json, warnings
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from scipy import stats
from transformers import AutoTokenizer, GPTNeoXForCausalLM

warnings.filterwarnings("ignore")

CKPT_DIR = Path(__file__).parent / "checkpoints" / "pythia-70m"
GEO_4K   = Path(__file__).parent / "results" / "token_geography_step4000.json"
GEO_143K = Path(__file__).parent / "results" / "token_geography_step143000.json"
RESULTS  = Path(__file__).parent / "subJ_switchboard_dynamics" / "results"

STEPS = ["step0", "step64", "step256", "step1000", "step4000",
         "step16000", "step32000", "step64000", "step100000", "step143000"]

# Phase 2: the LID cliff (step256→step4000)
P2_PAIRS = {("step256", "step1000"), ("step1000", "step4000")}
# Phase 3: the plateau (step4000→step143000)
P3_PAIRS = {("step4000", "step16000"), ("step16000", "step32000"),
            ("step32000", "step64000"), ("step64000", "step100000"),
            ("step100000", "step143000")}

EPS = 1e-12


def load_embedding(step):
    path = CKPT_DIR / step
    m = GPTNeoXForCausalLM.from_pretrained(str(path), torch_dtype=torch.float32)
    emb = m.gpt_neox.embed_in.weight.detach().float().numpy()
    del m
    return emb


def get_freq_ranks():
    """BOS forward pass at step143000 → log P(token|BOS) → frequency rank."""
    path = CKPT_DIR / "step143000"
    print("  Frequency pass (step143000)...", flush=True)
    m   = GPTNeoXForCausalLM.from_pretrained(str(path), torch_dtype=torch.float32)
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
    bos_id = tok.bos_token_id or 0
    inp = torch.tensor([[bos_id]])
    m.eval()
    with torch.no_grad():
        out = m(inp)
    logits = out.logits[0, -1, :].float().numpy()
    del m
    log_z = np.log(np.sum(np.exp(logits - logits.max()))) + logits.max()
    log_freq = logits - log_z
    # rank 1 = most frequent (highest log_freq → lowest positive rank value)
    freq_rank = stats.rankdata(-log_freq)
    print(f"  V={len(freq_rank)}", flush=True)
    return freq_rank


def load_geo(path):
    with open(path) as f:
        records = json.load(f)
    return {r['id']: r for r in records}


def gstats(vals):
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)])
    if len(v) == 0:
        return dict(n=0)
    return dict(
        n      = int(len(v)),
        mean   = float(np.mean(v)),
        median = float(np.median(v)),
        p25    = float(np.percentile(v, 25)),
        p75    = float(np.percentile(v, 75)),
        std    = float(np.std(v)),
    )


def ks2(a, b):
    a = [x for x in a if x is not None and np.isfinite(x)]
    b = [x for x in b if x is not None and np.isfinite(x)]
    if not a or not b:
        return None
    d, p = stats.ks_2samp(a, b)
    return dict(D=float(d), p=float(p))


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)

    # ── Geography + T2 groupings ──────────────────────────────────────────────
    print("Loading geography...", flush=True)
    geo4k  = load_geo(GEO_4K)
    geo143 = load_geo(GEO_143K)

    zone_143 = {i: geo143[i]['zone'] for i in geo143}
    zone_4k  = {i: geo4k[i]['zone']  for i in geo4k}

    migrants  = frozenset(i for i in geo143
                          if zone_143[i] == 'switchboard'
                          and zone_4k.get(i) != 'switchboard')
    stable_sw = frozenset(i for i in geo143
                          if zone_143[i] == 'switchboard'
                          and zone_4k.get(i) == 'switchboard')
    stable_int = frozenset(i for i in geo143
                           if zone_143[i] == 'interior'
                           and zone_4k.get(i) == 'interior')

    print(f"  migrants={len(migrants)}  stable_sw={len(stable_sw)}"
          f"  stable_int={len(stable_int)}", flush=True)

    # ── Frequency ranks → quartile split within switchboard ──────────────────
    print("\nComputing frequency ranks...", flush=True)
    freq_rank = get_freq_ranks()
    V_freq = len(freq_rank)

    sw_ids  = sorted(i for i in geo143 if zone_143[i] == 'switchboard' and i < V_freq)
    sw_freq = np.array([freq_rank[i] for i in sw_ids])
    q25, q50, q75 = np.percentile(sw_freq, [25, 50, 75])
    sw_quartile = {}
    for i, fr in zip(sw_ids, sw_freq):
        if   fr <= q25: sw_quartile[i] = 'Q1_most_frequent'
        elif fr <= q50: sw_quartile[i] = 'Q2'
        elif fr <= q75: sw_quartile[i] = 'Q3'
        else:           sw_quartile[i] = 'Q4_least_frequent'

    # ── Load all embeddings ───────────────────────────────────────────────────
    print("\nLoading embeddings...", flush=True)
    embeddings = {}
    for step in STEPS:
        ckpt = CKPT_DIR / step
        if not ckpt.exists():
            print(f"  [{step}] missing, skip")
            continue
        embeddings[step] = load_embedding(ckpt)
        print(f"  [{step}] {embeddings[step].shape}", flush=True)

    available = [s for s in STEPS if s in embeddings]
    n_steps = len(available)
    V = embeddings[available[0]].shape[0]

    # Stack: (n_steps, V, D)
    print("\nStacking embeddings...", flush=True)
    emb_arr = np.stack([embeddings[s] for s in available], axis=0)
    del embeddings   # free ~1 GB

    # Consecutive deltas: (n_pairs, V, D) and magnitudes: (n_pairs, V)
    print("Computing deltas...", flush=True)
    deltas = np.diff(emb_arr, axis=0).astype(np.float32)
    mags   = np.linalg.norm(deltas, axis=2)            # (n_pairs, V)
    n_pairs = n_steps - 1

    pair_labels = [(available[i], available[i+1]) for i in range(n_pairs)]
    p2_idx = [j for j, pair in enumerate(pair_labels) if pair in P2_PAIRS]
    p3_idx = [j for j, pair in enumerate(pair_labels) if pair in P3_PAIRS]

    # ── Per-token scalar metrics ──────────────────────────────────────────────
    mean_mag_all = np.mean(mags, axis=0)
    std_mag_all  = np.std(mags,  axis=0)
    mean_mag_p2  = np.mean(mags[p2_idx], axis=0) if p2_idx else np.full(V, np.nan)
    mean_mag_p3  = np.mean(mags[p3_idx], axis=0) if p3_idx else np.full(V, np.nan)

    total_disp = np.linalg.norm(emb_arr[-1] - emb_arr[0], axis=1).astype(np.float32)
    del emb_arr

    # cos_ratio: total_disp / (mean_mag × √n_pairs)
    # 1.0 = pure random walk; > 1 = net drift; < 1 = anti-persistent / oscillating
    with np.errstate(invalid='ignore', divide='ignore'):
        cos_ratio = total_disp / (mean_mag_all * np.sqrt(n_pairs))
    cos_ratio = np.where(mean_mag_all < EPS, np.nan, cos_ratio)

    # Directional consistency across consecutive update pairs
    print("Computing directional consistency...", flush=True)
    n_triplets = n_pairs - 1
    cos_sum = np.zeros(V, dtype=np.float64)
    cos_cnt = np.zeros(V, dtype=np.int32)
    for t in range(n_triplets):
        m1 = mags[t]
        m2 = mags[t + 1]
        valid = (m1 > EPS) & (m2 > EPS)
        dots = np.sum(deltas[t] * deltas[t + 1], axis=1)
        c = np.where(valid, dots / (m1 * m2), 0.0)
        cos_sum += np.where(valid, c,          0.0)
        cos_cnt += valid.astype(np.int32)

    mean_cos_consec = np.where(cos_cnt > 0, cos_sum / cos_cnt, np.nan)
    del deltas

    # ── Assign tokens to groups ───────────────────────────────────────────────
    print("Aggregating by group...", flush=True)

    group_data = defaultdict(lambda: defaultdict(list))

    def add(group_key, i):
        d = group_data[group_key]
        d['mean_mag_all'].append(float(mean_mag_all[i]))
        d['std_mag_all'].append(float(std_mag_all[i]))
        d['mean_mag_p2'].append(float(mean_mag_p2[i]) if np.isfinite(mean_mag_p2[i]) else None)
        d['mean_mag_p3'].append(float(mean_mag_p3[i]) if np.isfinite(mean_mag_p3[i]) else None)
        d['total_disp'].append(float(total_disp[i]))
        d['cos_ratio'].append(float(cos_ratio[i]) if np.isfinite(cos_ratio[i]) else None)
        d['mean_cos_consec'].append(float(mean_cos_consec[i]) if np.isfinite(mean_cos_consec[i]) else None)

    for i in range(V):
        if i not in zone_143:
            continue
        z = zone_143[i]
        if z == 'switchboard':
            if i in migrants:
                add('migrant', i)
            elif i in stable_sw:
                add('stable_sw', i)
            else:
                add('other_sw', i)
            if i in sw_quartile:
                add(f'sw_{sw_quartile[i]}', i)
        elif z == 'interior':
            add('stable_int' if i in stable_int else 'other_int', i)
        else:
            add('middle', i)

    # ── Report ────────────────────────────────────────────────────────────────
    metrics = [
        ('mean_mag_all',    'Mean update magnitude (all pairs)'),
        ('mean_mag_p2',     'Mean update magnitude (Phase 2 only)'),
        ('mean_mag_p3',     'Mean update magnitude (Phase 3 only)'),
        ('total_disp',      'Total displacement step0→step143k'),
        ('cos_ratio',       'cos_ratio (1=random walk, >1=drift)'),
        ('mean_cos_consec', 'Directional consistency (cos consecutive updates)'),
    ]
    primary_groups = ['migrant', 'stable_sw', 'stable_int', 'middle']

    print("\n" + "=" * 72)
    print("RESULTS: Brownian vs Frozen decomposition of the switchboard")
    print("=" * 72)

    print("\n── Group sizes ──")
    for gk in primary_groups + ['sw_Q1_most_frequent', 'sw_Q2',
                                  'sw_Q3', 'sw_Q4_least_frequent']:
        print(f"  {gk:<28}: n={len(group_data[gk].get('mean_mag_all', []))}")

    for metric_key, label in metrics:
        print(f"\n── {label} ──")
        for gk in primary_groups:
            vals = [v for v in group_data[gk][metric_key] if v is not None]
            if not vals:
                continue
            med  = np.median(vals)
            mean = np.mean(vals)
            print(f"  {gk:<20} n={len(vals):>5}  median={med:.5f}  mean={mean:.5f}")
        # Within-switchboard quartiles for mean_mag_all and mean_cos_consec
        if metric_key in ('mean_mag_all', 'mean_cos_consec'):
            for q in ['sw_Q1_most_frequent', 'sw_Q2', 'sw_Q3', 'sw_Q4_least_frequent']:
                vals = [v for v in group_data[q][metric_key] if v is not None]
                if vals:
                    print(f"    {q:<30} n={len(vals):>4}  median={np.median(vals):.5f}")

    # ── PJ4: phase separation ─────────────────────────────────────────────────
    print("\n── PJ4 — Phase 2 / Phase 3 magnitude ratio ──")
    for gk in primary_groups:
        p2v = np.array([v for v in group_data[gk]['mean_mag_p2'] if v is not None])
        p3v = np.array([v for v in group_data[gk]['mean_mag_p3'] if v is not None])
        if len(p2v) and len(p3v):
            ratio = np.median(p2v) / (np.median(p3v) + EPS)
            print(f"  {gk:<20}: p2={np.median(p2v):.5f}  p3={np.median(p3v):.5f}"
                  f"  ratio={ratio:.2f}×")

    # ── KS tests ──────────────────────────────────────────────────────────────
    print("\n── Statistical tests ──")
    ks_results = {}

    def kv(gk, mk):
        return [v for v in group_data[gk][mk] if v is not None]

    # PJ1: frozen (stable_sw) moves less than Brownian (migrant)
    pj1 = ks2(kv('stable_sw', 'mean_mag_all'), kv('migrant', 'mean_mag_all'))
    dir1 = np.median(kv('stable_sw', 'mean_mag_all')) < \
           np.median(kv('migrant', 'mean_mag_all'))
    print(f"  PJ1 KS(stable_sw vs migrant, mean_mag_all):"
          f"  D={pj1['D']:.3f}  p={pj1['p']:.3e}"
          f"  direction_confirmed={dir1}")
    ks_results['PJ1'] = {**pj1, 'direction_confirmed': bool(dir1)}

    # PJ2: migrants have lower directional consistency than interior
    pj2 = ks2(kv('migrant', 'mean_cos_consec'), kv('stable_int', 'mean_cos_consec'))
    if pj2:
        mig_med = np.nanmedian(kv('migrant', 'mean_cos_consec'))
        int_med = np.nanmedian(kv('stable_int', 'mean_cos_consec'))
        dir2 = mig_med < int_med
        print(f"  PJ2 KS(migrant vs stable_int, mean_cos_consec):"
              f"  D={pj2['D']:.3f}  p={pj2['p']:.3e}"
              f"  direction_confirmed={dir2}"
              f"  (migrant_med={mig_med:.4f}  int_med={int_med:.4f})")
        ks_results['PJ2'] = {**pj2, 'direction_confirmed': bool(dir2)}

    # PJ3: cos_ratio — migrants near 1 (random walk), interior above 1 (drift)
    pj3 = ks2(kv('migrant', 'cos_ratio'), kv('stable_int', 'cos_ratio'))
    if pj3:
        mig_cr = np.nanmedian(kv('migrant', 'cos_ratio'))
        int_cr = np.nanmedian(kv('stable_int', 'cos_ratio'))
        print(f"  PJ3 KS(migrant vs stable_int, cos_ratio):"
              f"  D={pj3['D']:.3f}  p={pj3['p']:.3e}"
              f"  migrant_med={mig_cr:.3f}  int_med={int_cr:.3f}"
              f"  (expect migrant < interior)")
        ks_results['PJ3'] = {**pj3,
                              'migrant_median': float(mig_cr),
                              'interior_median': float(int_cr)}

    # Bonus: stable_sw vs migrant directional consistency
    pj_bonus = ks2(kv('stable_sw', 'mean_cos_consec'), kv('migrant', 'mean_cos_consec'))
    if pj_bonus:
        sw_med  = np.nanmedian(kv('stable_sw', 'mean_cos_consec'))
        mig_med = np.nanmedian(kv('migrant',   'mean_cos_consec'))
        print(f"  BONUS KS(stable_sw vs migrant, mean_cos_consec):"
              f"  D={pj_bonus['D']:.3f}  p={pj_bonus['p']:.3e}"
              f"  sw_med={sw_med:.4f}  migrant_med={mig_med:.4f}")
        ks_results['BONUS_sw_vs_migrant_cos'] = pj_bonus

    # ── Save ─────────────────────────────────────────────────────────────────
    summary = {}
    for gk in list(primary_groups) + ['sw_Q1_most_frequent', 'sw_Q2',
                                        'sw_Q3', 'sw_Q4_least_frequent']:
        summary[gk] = {mk: gstats(group_data[gk][mk]) for mk, _ in metrics}

    out = dict(
        phases=dict(
            p2_pairs=list(map(list, P2_PAIRS)),
            p3_pairs=list(map(list, P3_PAIRS)),
        ),
        group_summary=summary,
        ks_tests=ks_results,
    )
    out_path = RESULTS / "switchboard_dynamics.json"
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
