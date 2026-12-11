"""
Experiment 21: Layer-by-layer H(t) in a deep model.

Strategy: teacher-forcing (no generation).
  - Feed (prompt + stored response text) to the model as a single forward pass.
  - Hook residual stream at every transformer block output.
  - Project each layer's RS through W_U to get per-layer logits → H(t).
  - Analyse only the response-token positions (skip the prompt prefix).

Regime labels come from classify_compare_log.jsonl:
  full_synth_label == 'reasoning'  →  committed
  full_synth_label == 'bullshit'   →  leisure

Run from classifier/:
  python experiments/21_layer_carrier_depth/measure_layer_h.py \
    --log classify_compare_log.jsonl \
    --model EleutherAI/pythia-1.4b \
    --n_committed 20 \
    --n_leisure 20 \
    --out runs/layer_carrier_depth/

Dependencies: transformer_lens torch numpy scipy matplotlib
"""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from scipy.fft import rfft, rfftfreq
import warnings
warnings.filterwarnings('ignore')


# ── carrier detection ─────────────────────────────────────────────────────────

def carrier_frequency(H: np.ndarray, n_perm: int = 10) -> tuple[float, float]:
    """Detrended FFT. Returns (freq_cycles_per_100t, z_score_vs_permutation_null)."""
    if len(H) < 30:
        return float('nan'), 0.0
    t = np.arange(len(H))
    H_det = H - np.polyval(np.polyfit(t, H, 2), t)
    freqs = rfftfreq(len(H_det)) * 100   # cycles / 100t
    power = np.abs(rfft(H_det))**2
    mask = freqs >= 1.5
    if not mask.any():
        return float('nan'), 0.0
    peak_freq = float(freqs[mask][np.argmax(power[mask])])
    peak_power = float(power[mask].max())
    rng = np.random.default_rng(0)
    null = [np.abs(rfft(rng.permutation(H_det)))[mask].max()**2 for _ in range(n_perm)]
    z = (peak_power - np.mean(null)) / (np.std(null) + 1e-12)
    return peak_freq, float(z)


# ── balanced accuracy (no sklearn needed) ─────────────────────────────────────

def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = float(((y_true == 1) & (y_pred == 1)).sum())
    fn = float(((y_true == 1) & (y_pred == 0)).sum())
    tn = float(((y_true == 0) & (y_pred == 0)).sum())
    fp = float(((y_true == 0) & (y_pred == 1)).sum())
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return (sens + spec) / 2.0


# ── prompt loading ────────────────────────────────────────────────────────────

def load_prompts(log_path: str, n_committed: int, n_leisure: int,
                 min_tokens: int = 80, max_tokens: int = 400,
                 seed: int = 42) -> list[dict]:
    """
    Load (prompt, response_text, regime) from classify_compare_log.jsonl.
    Regime: 'committed' (full_synth_label==reasoning) / 'leisure' (bullshit).
    One entry per (entry, model) pair with n_tokens in [min_tokens, max_tokens].
    """
    committed, leisure = [], []
    with open(log_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            for model, resp in entry.get('responses', {}).items():
                n_tok = resp.get('n_tokens', 0)
                if not (min_tokens <= n_tok <= max_tokens):
                    continue
                label = resp.get('full_synth_label', '')
                text = resp.get('text', '')
                if not text:
                    continue
                rec = {
                    'prompt':  entry['prompt'],
                    'text':    text,
                    'model':   model,
                    'n_tokens': n_tok,
                    'regime':  None,
                    'synth_prob': resp.get('full_synth_prob', float('nan')),
                }
                if label == 'reasoning':
                    rec['regime'] = 'committed'
                    committed.append(rec)
                elif label == 'bullshit':
                    rec['regime'] = 'leisure'
                    leisure.append(rec)

    rng = random.Random(seed)
    rng.shuffle(committed)
    rng.shuffle(leisure)
    selected = committed[:n_committed] + leisure[:n_leisure]
    print(f"Loaded {min(n_committed, len(committed))} committed "
          f"+ {min(n_leisure, len(leisure))} leisure "
          f"(requested {n_committed}+{n_leisure}; "
          f"available {len(committed)}+{len(leisure)})")
    return selected


# ── per-layer H(t) extraction via teacher-forcing ────────────────────────────

def extract_layer_h(model_name: str, samples: list[dict],
                    device: str = 'auto',
                    max_seq_len: int = 512) -> tuple[list[dict], int]:
    """
    Forward pass on (prompt + response text) for each sample.

    Uses run_with_hooks (NOT run_with_cache) so residual streams are never
    accumulated in memory. Each layer's hook computes H(t) inline and
    immediately discards the RS tensor. Peak memory = one RS at a time.

    Returns (rows, n_layers) where each row has:
      sample_id, regime, layer, H_mean, H_std, carrier_freq, carrier_z,
      n_response_tokens
    """
    from transformer_lens import HookedTransformer

    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Loading {model_name} on {device}...")
    model = HookedTransformer.from_pretrained(
        model_name, device=device,
        dtype=torch.float16 if device == 'cuda' else torch.float32,
    )
    model.eval()
    n_layers = model.cfg.n_layers
    print(f"  {n_layers} layers, d_model={model.cfg.d_model}, vocab={model.cfg.d_vocab}")

    W_U      = model.W_U.detach().float()  # (d_model, vocab) in fp32, on device
    ln_final = model.ln_final              # final layer norm

    rows = []

    for sid, sample in enumerate(samples):
        full_text  = sample['prompt'] + ' ' + sample['text']
        prompt_only = sample['prompt']

        tokens_full   = model.to_tokens(full_text,   prepend_bos=True)[0]
        tokens_prompt = model.to_tokens(prompt_only, prepend_bos=True)[0]

        # Truncate to max_seq_len to avoid OOM on very long responses
        if len(tokens_full) > max_seq_len:
            tokens_full = tokens_full[:max_seq_len]

        n_prompt = len(tokens_prompt)
        n_full   = len(tokens_full)
        n_resp   = n_full - n_prompt

        print(f"  [{sid+1}/{len(samples)}] {sample['regime']:9s} "
              f"n_prompt={n_prompt} n_resp={n_resp} "
              f"(model={sample['model']})")

        if n_resp < 30:
            print(f"    skip: response too short after truncation ({n_resp} tokens)")
            continue

        # Accumulator: filled by hooks during the single forward pass
        layer_h: dict[int, np.ndarray] = {}

        def make_hook(layer_idx: int, n_p: int):
            def hook_fn(RS, hook):
                # RS shape: (1, seq_len, d_model) — batch dim present in TL hooks
                RS_resp = RS[0, n_p:n_full].detach()  # (n_resp, d_model)
                with torch.no_grad():
                    normed = ln_final(RS_resp).float()  # (n_resp, d_model) in fp32
                    # Chunk over token positions: max alloc = chunk × vocab × 4 bytes
                    # (64 × 50304 × 4 = 12 MB vs n_resp × 50304 × 4 = up to 200 MB)
                    H_chunks = []
                    for s in range(0, normed.size(0), 64):
                        chunk = normed[s:s+64] @ W_U             # (≤64, vocab)
                        lp    = torch.log_softmax(chunk, dim=-1)
                        H_chunks.append(-(torch.exp(lp) * lp).sum(-1))
                        del chunk, lp
                    H_t = torch.cat(H_chunks).cpu().numpy()
                layer_h[layer_idx] = H_t
                return RS
            return hook_fn

        # Build hook list:
        #   layer 0 = blocks.0.hook_resid_pre  (embed + positional, before any block)
        #   layer i = blocks.i-1.hook_resid_post  (after block i-1)
        # hook_embed is token-only (no positional) — wrong for logit-lens projection.
        fwd_hooks = [('blocks.0.hook_resid_pre', make_hook(0, n_prompt))]
        for i in range(n_layers):
            fwd_hooks.append((f'blocks.{i}.hook_resid_post', make_hook(i + 1, n_prompt)))

        with torch.no_grad():
            model.run_with_hooks(
                tokens_full.unsqueeze(0),
                fwd_hooks=fwd_hooks,
                return_type=None,   # don't need the logits output
            )

        # Convert collected H traces → scalar stats + carrier
        for layer_idx, H_t in layer_h.items():
            cf, z = carrier_frequency(H_t)
            rows.append({
                'sample_id':         sid,
                'regime':            sample['regime'],
                'layer':             layer_idx,
                'H_mean':            float(H_t.mean()),
                'H_std':             float(H_t.std()),
                'carrier_freq':      cf,
                'carrier_z':         z,
                'n_response_tokens': n_resp,
            })

        layer_h.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return rows, n_layers


# ── per-layer analysis ────────────────────────────────────────────────────────

def analyse(rows: list[dict], n_layers: int) -> list[dict]:
    """Aggregate over samples per layer: carrier freq, std, regime accuracy."""
    by_layer: dict[int, list] = {}
    for r in rows:
        by_layer.setdefault(r['layer'], []).append(r)

    stats = []
    for layer_idx in sorted(by_layer):
        lr = by_layer[layer_idx]
        carrier_freqs = [r['carrier_freq'] for r in lr
                         if not (isinstance(r['carrier_freq'], float)
                                 and np.isnan(r['carrier_freq']))]
        mean_Hs  = np.array([r['H_mean'] for r in lr])
        regimes  = [r['regime'] for r in lr]
        y_true   = np.array([1 if r == 'committed' else 0 for r in regimes])

        # Best threshold for committed/leisure via mean_H
        best_acc = 0.5
        for pct in np.arange(10, 90, 5):
            θ = float(np.percentile(mean_Hs, pct))
            y_pred = (mean_Hs < θ).astype(int)
            if 0 < y_pred.sum() < len(y_pred):
                best_acc = max(best_acc, balanced_accuracy(y_true, y_pred))

        committed_Hs = [r['H_mean'] for r in lr if r['regime'] == 'committed']
        leisure_Hs   = [r['H_mean'] for r in lr if r['regime'] == 'leisure']

        stats.append({
            'layer':               layer_idx,
            'carrier_freq_mean':   float(np.mean(carrier_freqs)) if carrier_freqs else float('nan'),
            'carrier_freq_std':    float(np.std(carrier_freqs))  if carrier_freqs else float('nan'),
            'regime_acc':          round(best_acc, 4),
            'H_mean_committed':    float(np.mean(committed_Hs)) if committed_Hs else float('nan'),
            'H_mean_leisure':      float(np.mean(leisure_Hs))   if leisure_Hs   else float('nan'),
            'n':                   len(lr),
        })
    return stats


# ── plot ──────────────────────────────────────────────────────────────────────

def make_plot(stats: list[dict], L_carrier: int | None, L_regime: int | None,
              out_path: Path):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        layers = [s['layer'] for s in stats]
        cf_mean = [s['carrier_freq_mean'] for s in stats]
        cf_std  = [s['carrier_freq_std']  for s in stats]
        acc     = [s['regime_acc']        for s in stats]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

        # Panel 1: carrier frequency
        ax1.plot(layers, cf_mean, 'b-o', ms=4, label='carrier freq (mean)')
        cf_lo = [m - s for m, s in zip(cf_mean, cf_std)]
        cf_hi = [m + s for m, s in zip(cf_mean, cf_std)]
        ax1.fill_between(layers, cf_lo, cf_hi, alpha=0.2)
        if L_carrier is not None:
            ax1.axvline(L_carrier, color='blue', ls='--', lw=1.5,
                        label=f'L_carrier={L_carrier}')
        if L_regime is not None:
            ax1.axvline(L_regime, color='red', ls='--', lw=1.5,
                        label=f'L_regime={L_regime}')
        ax1.set_ylabel('Carrier freq (cycles/100t)')
        ax1.legend(fontsize=8)
        ax1.set_title('Carrier frequency vs layer depth')

        # Panel 2: regime accuracy
        ax2.plot(layers, acc, 'r-o', ms=4, label='regime accuracy (balanced)')
        ax2.axhline(0.75, color='gray', ls=':', lw=1, label='75% threshold')
        if L_carrier is not None:
            ax2.axvline(L_carrier, color='blue', ls='--', lw=1.5)
        if L_regime is not None:
            ax2.axvline(L_regime, color='red', ls='--', lw=1.5)
        ax2.set_ylabel('Balanced accuracy')
        ax2.set_xlabel('Layer (0 = embedding)')
        ax2.legend(fontsize=8)
        ax2.set_title('Regime classification accuracy vs layer depth')

        fig.tight_layout()
        fig.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f'Profile plot saved to {out_path}')
    except Exception as e:
        print(f'Plot skipped: {e}')


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--log',         default='classify_compare_log.jsonl')
    ap.add_argument('--model',       default='EleutherAI/pythia-1.4b')
    ap.add_argument('--n_committed', type=int, default=20)
    ap.add_argument('--n_leisure',   type=int, default=20)
    ap.add_argument('--min_tokens',  type=int, default=80)
    ap.add_argument('--max_tokens',  type=int, default=400)
    ap.add_argument('--max_seq_len', type=int, default=512,
                    help='Hard cap on total tokens per sample (prompt+response). '
                         'Prevents OOM on long responses. Lower to 256 if still OOM.')
    ap.add_argument('--out',         default='runs/layer_carrier_depth/')
    ap.add_argument('--device',      default='auto')
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading prompts...")
    samples = load_prompts(args.log, args.n_committed, args.n_leisure,
                           args.min_tokens, args.max_tokens)
    if len(samples) < 10:
        print("ERROR: not enough samples. Check log path and token filters.")
        return

    print(f"\nRunning layer-by-layer extraction on {len(samples)} samples...")
    rows, n_layers = extract_layer_h(args.model, samples, args.device,
                                     args.max_seq_len)

    if not rows:
        print("ERROR: no rows produced. Check model loading.")
        return

    print(f"\nAnalysing {len(rows)} (sample, layer) records...")
    stats = analyse(rows, n_layers)

    # Determine L_carrier and L_regime
    # L_carrier: first layer where carrier freq is within 0.5 of final-layer value
    final_cf = stats[-1]['carrier_freq_mean']
    L_carrier = next(
        (s['layer'] for s in stats
         if not np.isnan(s['carrier_freq_mean'])
         and abs(s['carrier_freq_mean'] - final_cf) < 0.5
         and s['layer'] < stats[-1]['layer']),
        None
    )
    # L_regime: first layer where regime accuracy >= 75%
    L_regime = next(
        (s['layer'] for s in stats if s['regime_acc'] >= 0.75),
        None
    )

    print(f"\n=== Results ===")
    print(f"  Model: {args.model} ({n_layers} layers)")
    print(f"  N samples: {len(samples)}")
    print(f"  Final-layer carrier: {final_cf:.2f} cycles/100t")
    print(f"  L_carrier (stable within 0.5 of final): layer {L_carrier}")
    print(f"  L_regime  (balanced_acc >= 75%):         layer {L_regime}")
    print()
    if L_carrier is not None and L_regime is not None:
        if L_carrier < L_regime:
            print(f"  Prediction CONFIRMED: L_carrier ({L_carrier}) < L_regime ({L_regime})")
        else:
            print(f"  Prediction FALSIFIED: L_carrier ({L_carrier}) >= L_regime ({L_regime})")
    else:
        if L_carrier is None:
            print("  WARNING: carrier did not stabilise — check carrier_freq profile")
        if L_regime is None:
            print("  WARNING: regime accuracy never reached 75% — check H_mean separation")

    # Print layer profile
    print(f"\n{'Layer':>6}  {'cf_mean':>8}  {'cf_std':>7}  {'regime_acc':>10}  "
          f"{'H_committed':>12}  {'H_leisure':>10}")
    for s in stats:
        cf = f"{s['carrier_freq_mean']:.2f}" if not np.isnan(s['carrier_freq_mean']) else ' nan'
        cs = f"{s['carrier_freq_std']:.2f}"  if not np.isnan(s['carrier_freq_std'])  else ' nan'
        hc = f"{s['H_mean_committed']:.3f}"  if not np.isnan(s['H_mean_committed'])  else ' nan'
        hl = f"{s['H_mean_leisure']:.3f}"    if not np.isnan(s['H_mean_leisure'])    else ' nan'
        print(f"  {s['layer']:4d}  {cf:>8}  {cs:>7}  {s['regime_acc']:>10.3f}  {hc:>12}  {hl:>10}")

    # Write TSV
    tsv_path = out_dir / 'layer_stats.tsv'
    with open(tsv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(stats[0].keys()), delimiter='\t')
        w.writeheader()
        w.writerows(stats)
    print(f"\nLayer stats written to {tsv_path}")

    # Write summary
    summary_path = out_dir / 'summary.txt'
    with open(summary_path, 'w') as f:
        f.write(f"Model: {args.model}\n")
        f.write(f"N layers: {n_layers}\n")
        f.write(f"N samples: {len(samples)}\n")
        f.write(f"Final-layer carrier: {final_cf:.2f} cycles/100t\n")
        f.write(f"L_carrier: {L_carrier}\n")
        f.write(f"L_regime:  {L_regime}\n")
        if L_carrier is not None and L_regime is not None:
            verdict = "CONFIRMED" if L_carrier < L_regime else "FALSIFIED"
            f.write(f"Prediction: {verdict} (L_carrier={L_carrier}, L_regime={L_regime})\n")
    print(f"Summary written to {summary_path}")

    make_plot(stats, L_carrier, L_regime, out_dir / 'profile.png')


if __name__ == '__main__':
    main()
