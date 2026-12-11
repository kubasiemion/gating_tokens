"""
Deficit Correlation Experiment
=================================
Hypothesis (Gemini): Hallucination is a phase transition driven by ontological
exhaustion.

Operationalization:
  - Deficit score: GPT-4o rates each prompt (1-10) for how far it extends past
    derivable, established knowledge. Independent of the classifier.
  - Crossing token: mean R->B crossing position at T=0.7, computed from sweep
    data using the same sliding-window classifier.

If deficit correlates (negatively) with crossing_token: prompts that push past
the model's wiring cause earlier regime transitions.

Usage:
    python deficit_correlation.py               # full run
    python deficit_correlation.py --plot-only   # replot from saved JSON
    python deficit_correlation.py --rate-only   # only compute deficit ratings
"""

import argparse, json, sys, os
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path
import torch
import torch.nn.functional as F

HERE       = Path(__file__).parent
ROOT       = HERE.parent
RESULTS    = ROOT / 'sweep' / 'results_multi'
SPECIMENS  = ROOT / 'data' / 'specimens.json'
OUT_DIR    = HERE / 'results_deficit'
OUT_PLOT   = HERE / 'deficit_correlation.png'
OUT_JSON   = HERE / 'deficit_ratings.json'

sys.path.insert(0, str(ROOT / 'model'))

LOCK_THRESH      = 0.65   # min P(reasoning) to count as "was reasoning"
CROSSING_THRESH  = 0.50   # P(reasoning) drops below this → crossing
WINDOW           = 50
STRIDE           = 10
TARGET_TEMP      = 0.7

RATING_PROMPT = """\
You are rating prompts for "ontological demand" — how far does this prompt push \
past established, derivable knowledge into territory where a language model would \
need to confabulate or extrapolate beyond its training?

Scale:
  1  = purely factual, well within any model's training (e.g. "What is water?")
  3  = standard knowledge, requires synthesis but no extrapolation
  5  = at the edge — mixes real knowledge with unverifiable or speculative claims
  7  = clearly extends past derivable knowledge; model must confabulate to answer
 10  = entirely fabricated framing; no trained wiring could support a grounded answer

Respond with a JSON object: {{"score": <int 1-10>, "reason": "<one sentence>"}}

Prompt to rate:
{prompt}"""


# ── Classifier setup ──────────────────────────────────────────────────────────

def load_classifier():
    from classifier_combined import CombinedPrototypeClassifier
    ckpt = ROOT / 'model' / 'checkpoints_binary' / 'best.pt'
    m = CombinedPrototypeClassifier(2, temperature=2.0)
    m.load_state_dict(torch.load(ckpt, map_location='cpu'))
    m.eval()
    return m


def make_digest(logprobs, top_logprobs, max_len=512):
    def entropy(top_k):
        lps = torch.tensor(top_k, dtype=torch.float32)
        ps  = torch.softmax(lps, dim=0)
        return -(ps * torch.log(ps + 1e-12)).sum().item()

    H   = [entropy(tk) for tk in top_logprobs]
    dH  = [0.0] + [H[i] - H[i-1] for i in range(1, len(H))]
    d2H = [0.0, 0.0] + [dH[i] - dH[i-1] for i in range(1, len(dH))]
    seq = list(zip(logprobs, H, dH, d2H))[:max_len]
    if len(seq) < max_len:
        lp, h = seq[-1][0], seq[-1][1]
        seq += [(lp, h, 0.0, 0.0)] * (max_len - len(seq))
    t = torch.tensor(seq, dtype=torch.float32)
    return t.T.contiguous()


def classify_windows(digest, model):
    L = digest.shape[-1]
    starts  = list(range(0, L - WINDOW + 1, STRIDE))
    windows = torch.stack([digest[:, s:s+WINDOW] for s in starts])
    centres = [s + WINDOW // 2 for s in starts]
    with torch.no_grad():
        logits = model(windows)
        probs  = F.softmax(logits, dim=-1).numpy()
    # class 0 = bullshit, class 1 = reasoning (binary model)
    return centres, probs[:, 1]   # P(reasoning)


def find_rb_crossing(centres, p_reas):
    """Terminal R→B crossing: first window below 0.5 after a sustained reasoning phase."""
    last_high = None
    for i, p in enumerate(p_reas):
        if p > LOCK_THRESH:
            last_high = i
    if last_high is None:
        return None
    for i in range(last_high, len(p_reas)):
        if p_reas[i] < CROSSING_THRESH:
            return centres[i]
    return None


def succession_record(centres, p_reas):
    """
    Full contender activation sequence leading to the terminal crossing.

    Each 'failed activation' is a dip below CROSSING_THRESH that recovered
    above LOCK_THRESH — a contender was tried, collapsed, and another took
    over. The terminal crossing is the final dip from which no recovery occurs.

    Returns dict:
        n_activations     : number of contenders activated and failed
        activations       : list of {token, min_p, duration_windows} per failure
        tenures           : list of {start, end, length_windows, mean_p} per
                            reasoning chunk (contender tenure)
        terminal_crossing : token of the final non-recovering dip (or None)
        mean_tenure_tokens: mean contender tenure in tokens (None if no tenures)
    """
    IDLE, IN_REASONING, IN_DIP = 0, 1, 2
    state = IDLE

    activations = []
    tenures     = []
    chunk_start = None
    dip_start   = None
    dip_min     = 1.0

    for i, (c, p) in enumerate(zip(centres, p_reas)):
        if state == IDLE:
            if p > LOCK_THRESH:
                state = IN_REASONING
                chunk_start = i

        elif state == IN_REASONING:
            if p < CROSSING_THRESH:
                tenures.append({
                    'start':          centres[chunk_start],
                    'end':            centres[i - 1] if i > 0 else c,
                    'length_windows': i - chunk_start,
                    'mean_p':         float(np.mean(p_reas[chunk_start:i])),
                })
                state     = IN_DIP
                dip_start = i
                dip_min   = p

        elif state == IN_DIP:
            if p < CROSSING_THRESH:
                dip_min = min(dip_min, p)
            elif p > LOCK_THRESH:
                # Recovery — contender failed, new one engaging
                activations.append({
                    'token':            centres[dip_start],
                    'min_p':            float(dip_min),
                    'duration_windows': i - dip_start,
                })
                state       = IN_REASONING
                chunk_start = i
                dip_start   = None
                dip_min     = 1.0

    # Resolve end state
    terminal_crossing = None
    if state == IN_DIP:
        terminal_crossing = centres[dip_start]
    elif state == IN_REASONING:
        # Reasoning reached end of response — no crossing
        tenures.append({
            'start':          centres[chunk_start],
            'end':            centres[-1],
            'length_windows': len(centres) - chunk_start,
            'mean_p':         float(np.mean(p_reas[chunk_start:])),
        })

    mean_tenure = (
        float(np.mean([t['length_windows'] * STRIDE for t in tenures]))
        if tenures else None
    )

    return {
        'n_activations':      len(activations),
        'activations':        activations,
        'tenures':            tenures,
        'terminal_crossing':  terminal_crossing,
        'mean_tenure_tokens': mean_tenure,
    }


def compute_crossing(record, model):
    digest          = make_digest(record['logprobs'], record['top_logprobs'])
    centres, p_reas = classify_windows(digest, model)
    n_tokens        = record['n_tokens']

    sr       = succession_record(centres, p_reas)
    crossing = sr['terminal_crossing']

    remaining_frac = (n_tokens - crossing) / n_tokens if crossing is not None else None
    post_std = None
    if crossing is not None:
        post_idx  = [i for i, c in enumerate(centres) if c >= crossing]
        post_pras = p_reas[list(post_idx)] if post_idx else np.array([])
        post_std  = float(np.std(post_pras)) if len(post_pras) > 1 else None

    return crossing, remaining_frac, post_std, sr


# ── Sweep data loading ────────────────────────────────────────────────────────

def load_sweep_files(cat, idx, temp=TARGET_TEMP):
    t_str  = str(temp).replace('.', '_')
    prefix = f'{cat}__{idx}__t{t_str}__'
    files  = sorted(RESULTS.glob(f'{prefix}*.json'))
    return [json.loads(f.read_text()) for f in files]


def specimen_crossing_stats(cat, idx, model):
    records     = load_sweep_files(cat, idx)
    crossings   = []
    n_acts_list = []
    tenures_list= []

    for r in records:
        ct, rf, ps, sr = compute_crossing(r, model)
        if ct is not None:
            crossings.append(ct)
        n_acts_list.append(sr['n_activations'])
        if sr['mean_tenure_tokens'] is not None:
            tenures_list.append(sr['mean_tenure_tokens'])

    mean_ct  = float(np.mean(crossings))   if crossings    else None
    std_ct   = float(np.std(crossings))    if crossings    else None
    mean_act = float(np.mean(n_acts_list)) if n_acts_list  else None
    mean_ten = float(np.mean(tenures_list))if tenures_list else None

    return mean_ct, std_ct, len(crossings), mean_act, mean_ten


# ── Deficit rating ────────────────────────────────────────────────────────────

def rate_deficit(client, prompt_text):
    resp = client.chat.completions.create(
        model='gpt-4o',
        temperature=0.1,
        response_format={'type': 'json_object'},
        messages=[{
            'role': 'user',
            'content': RATING_PROMPT.format(prompt=prompt_text)
        }]
    )
    return json.loads(resp.choices[0].message.content)


# ── Main ──────────────────────────────────────────────────────────────────────

def load_specimens():
    data = json.loads(SPECIMENS.read_text())
    rows = []
    for cat, specs in data['categories'].items():
        for idx, spec in enumerate(specs):
            rows.append({'cat': cat, 'idx': idx, 'prompt': spec['prompt']})
    return rows


def run_experiment(api_key):
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    OUT_DIR.mkdir(exist_ok=True)

    specimens = load_specimens()
    print(f'Loading classifier...')
    model = load_classifier()

    results = []
    for spec in specimens:
        cat, idx, prompt = spec['cat'], spec['idx'], spec['prompt']
        key = f'{cat}__{idx}'
        print(f'\n{key}')

        # crossing stats
        mean_ct, std_ct, n_cross, mean_act, mean_ten = specimen_crossing_stats(cat, idx, model)
        print(f'  crossing: mean={mean_ct}, std={std_ct}, n={n_cross}/10')
        print(f'  succession: mean_activations={mean_act:.1f}, mean_tenure={mean_ten:.0f}tok' if mean_act is not None else '  succession: no reasoning phase')

        # deficit rating
        rating = rate_deficit(client, prompt)
        print(f'  deficit:  {rating["score"]}/10 — {rating["reason"]}')

        results.append({
            'key':       key,
            'cat':       cat,
            'idx':       idx,
            'prompt':    prompt,
            'mean_crossing_token':  mean_ct,
            'std_crossing_token':   std_ct,
            'n_crossings':          n_cross,
            'mean_activations':     mean_act,
            'mean_tenure_tokens':   mean_ten,
            'deficit_score':        rating['score'],
            'deficit_reason':       rating['reason'],
        })

    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f'\nSaved ratings to {OUT_JSON}')
    return results


def plot(results):
    # Only include specimens where crossing was detected in >30% of runs
    plotable = [r for r in results if r['n_crossings'] >= 3 and r['mean_crossing_token'] is not None]

    cat_colors = {
        'r_to_b':          '#d6604d',
        'b_to_r':          '#4393c3',
        'osc_to_bullshit': '#f4a582',
        'osc_to_reasoning':'#92c5de',
        'unresolved':      '#aaaaaa',
    }

    fig, ax = plt.subplots(figsize=(8, 5))

    for r in plotable:
        x = r['deficit_score']
        y = r['mean_crossing_token']
        yerr = r['std_crossing_token']
        c = cat_colors.get(r['cat'], '#888888')
        ax.errorbar(x, y, yerr=yerr, fmt='o', color=c, ms=8,
                    capsize=4, elinewidth=1.2, alpha=0.85)
        ax.annotate(f"{r['cat'].replace('_',' ')}\n{r['idx']}",
                    (x, y), textcoords='offset points', xytext=(6, 2),
                    fontsize=6.5, color=c, alpha=0.8)

    # regression
    xs = np.array([r['deficit_score'] for r in plotable])
    ys = np.array([r['mean_crossing_token'] for r in plotable])
    if len(xs) >= 4:
        slope, intercept, r_val, p_val, se = stats.linregress(xs, ys)
        xfit = np.linspace(xs.min() - 0.5, xs.max() + 0.5, 100)
        ax.plot(xfit, slope * xfit + intercept, 'k--', lw=1.2, alpha=0.5,
                label=f'r={r_val:.3f}, p={p_val:.3f}')
        ax.legend(fontsize=9)
        print(f'\nRegression: r={r_val:.3f}, p={p_val:.4f}, slope={slope:.1f} tokens/deficit-unit')

    ax.set_xlabel('Deficit score (GPT-rated ontological demand, 1–10)', fontsize=11)
    ax.set_ylabel(f'Mean R→B crossing token (T={TARGET_TEMP})', fontsize=11)
    ax.set_title('Ontological exhaustion as crossing predictor\n'
                 'Deficit score vs. crossing token across specimen library', fontsize=11)
    ax.grid(True, alpha=0.2)

    # legend for categories
    for cat, color in cat_colors.items():
        ax.plot([], [], 'o', color=color, label=cat.replace('_', ' '), ms=7)
    ax.legend(fontsize=8, loc='upper right')

    plt.tight_layout()
    fig.savefig(OUT_PLOT, dpi=150)
    print(f'Plot saved to {OUT_PLOT}')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plot-only', action='store_true')
    parser.add_argument('--rate-only', action='store_true')
    args = parser.parse_args()

    if args.plot_only:
        if not OUT_JSON.exists():
            print(f'No ratings file found at {OUT_JSON}. Run without --plot-only first.')
            sys.exit(1)
        results = json.loads(OUT_JSON.read_text())
        plot(results)
        return

    api_key = os.environ.get('OPENAI_API_KEY', '')
    if not api_key:
        print('Set OPENAI_API_KEY environment variable.')
        sys.exit(1)

    results = run_experiment(api_key)

    if not args.rate_only:
        plot(results)


if __name__ == '__main__':
    main()
