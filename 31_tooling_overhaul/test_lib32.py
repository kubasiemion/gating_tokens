"""
test_lib32.py — Validation tests for lib32 new instruments.

Tests:
  1. Synthetic H trace — unit tests for detect_gates, detect_bursts, span_stats
  2. Carry seqA (Exp 33) — no burst expected at shallow carries (depth-1/2)
  3. Carry seqB (Exp 33) — burst expected at 999→1000 (depth-3)
  4. Natural-text H trace from Exp 37 varentropy_sample (reconstructed positions)

Run from classifier/experiments/31_tooling_overhaul/:
    python test_lib32.py
"""

import sys, json, os
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import lib32

CARRY33 = os.path.join(os.path.dirname(__file__), '../33_decimal_carry/results/carry_gate_combined.json')
EXP37_SAMPLE = os.path.join(os.path.dirname(__file__), '../37_varentropy/results/varentropy_sample.json')

PASS = '\033[32mPASS\033[0m'
FAIL = '\033[31mFAIL\033[0m'

def check(label, condition, detail=''):
    status = PASS if condition else FAIL
    print(f'  {status}  {label}' + (f'  [{detail}]' if detail else ''))
    return condition

# ─────────────────────────────────────────────────────────────────────────────
# 1. Synthetic unit tests
# ─────────────────────────────────────────────────────────────────────────────

def test_synthetic():
    print('\n=== 1. Synthetic H traces ===')

    # 1a. Pure attractor: no gates, no bursts
    h_flat = np.full(100, 0.02)
    gates = lib32.detect_gates(h_flat)
    check('attractor: zero gates', len(gates) == 0, f'got {len(gates)}')

    bursts = lib32.detect_bursts(gates, h_flat)
    check('attractor: zero bursts', len(bursts) == 0)

    sp = lib32.span_stats(gates, 100)
    check('attractor: span n_spans=0', sp['n_spans'] == 0)

    # 1b. Single clean gate
    h_single = np.full(100, 0.01)
    h_single[50] = 2.5
    gates = lib32.detect_gates(h_single)
    check('single gate: detected', len(gates) == 1, f'got {len(gates)}')
    check('single gate: position correct', gates[0].t == 50, f't={gates[0].t}')
    check('single gate: H_peak correct', abs(gates[0].H_peak - 2.5) < 0.01,
          f'H={gates[0].H_peak:.3f}')
    check('single gate: margin_class unknown (no margin given)', gates[0].margin_class == 'unknown')

    bursts = lib32.detect_bursts(gates, h_single)
    check('single gate: no burst', len(bursts) == 0)

    # 1c. Gate doubling with valid trough (trough < THETA_LOW)
    h_double = np.full(200, 0.01)
    h_double[80] = 3.0   # first peak
    h_double[85] = 3.0   # second peak (gap=5, within BURST_WINDOW=10)
    # trough at 81-84: 0.01 < THETA_LOW (0.15) → valid
    gates = lib32.detect_gates(h_double)
    check('doubling: 2 gates detected', len(gates) == 2, f'got {len(gates)}')

    bursts = lib32.detect_bursts(gates, h_double)
    check('doubling: 1 burst detected', len(bursts) == 1, f'got {len(bursts)}')
    if bursts:
        b = bursts[0]
        check('doubling: order=2', b.order == 2, f'order={b.order}')
        check('doubling: gap=5', b.gaps == [5], f'gaps={b.gaps}')
        check('doubling: trough valid (< THETA_LOW)', b.trough_valid[0],
              f'trough={b.trough_H[0]:.3f}')
        check('doubling: is_valid=True', b.is_valid)
        check('doubling: clock-spaced (gap 5 ≤ CLOCK_WINDOW 6)', b.is_clock_spaced)

    # 1d. Ragged single event: trough does NOT return to baseline
    h_ragged = np.full(200, 0.01)
    h_ragged[80] = 3.0
    h_ragged[81] = 0.6   # trough > THETA_LOW (0.15) → invalid trough
    h_ragged[82] = 0.5
    h_ragged[83] = 3.0
    gates_r = lib32.detect_gates(h_ragged)
    bursts_r = lib32.detect_bursts(gates_r, h_ragged)
    valid_r = [b for b in bursts_r if b.is_valid]
    check('ragged event: burst found but is_valid=False (Fable kill-test)',
          len(bursts_r) > 0 and len(valid_r) == 0,
          f'n_bursts={len(bursts_r)} valid={len(valid_r)}')

    # 1e. Tripling (order-3 burst)
    h_triple = np.full(300, 0.01)
    h_triple[100] = 2.5
    h_triple[104] = 2.5
    h_triple[108] = 2.5
    # all troughs at 0.01 — valid
    gates_t = lib32.detect_gates(h_triple)
    bursts_t = lib32.detect_bursts(gates_t, h_triple)
    check('tripling: detected', len(bursts_t) > 0)
    if bursts_t:
        check('tripling: order=3', bursts_t[0].order == 3, f'order={bursts_t[0].order}')
        check('tripling: is_valid=True', bursts_t[0].is_valid)

    # 1f. span_stats on 3-gate sequence
    h_spans = np.full(200, 0.01)
    h_spans[30] = 2.0; h_spans[60] = 2.0; h_spans[140] = 2.0
    gates_s = lib32.detect_gates(h_spans)
    sp_s = lib32.span_stats(gates_s, 200)
    check('span_stats: n_spans=2', sp_s['n_spans'] == 2, f'n_spans={sp_s["n_spans"]}')
    check('span_stats: spans=[30,80]', sp_s['spans'] == [30, 80],
          f'spans={sp_s["spans"]}')
    check('span_stats: mean=55.0', abs(sp_s['mean'] - 55.0) < 0.1, f'mean={sp_s["mean"]}')

    # 1g. GateEvent margin classification with margin array
    h_m = np.full(100, 0.01)
    h_m[50] = 2.0
    margin = np.full(100, 5.0)   # large margin → 'decided'
    gates_m = lib32.detect_gates(h_m, margin=margin)
    check('margin decided: classified', len(gates_m) == 1)
    if gates_m:
        check('margin decided: class=decided', gates_m[0].margin_class == 'decided',
              f'got {gates_m[0].margin_class}')

    margin2 = np.full(100, 0.1)   # near-zero → 'deadlocked'
    gates_m2 = lib32.detect_gates(h_m, margin=margin2)
    if gates_m2:
        check('margin deadlocked: class=deadlocked', gates_m2[0].margin_class == 'deadlocked',
              f'got {gates_m2[0].margin_class}')

    # 1h. margin_filter: only deadlocked gates returned
    h_mixed = np.full(200, 0.01)
    h_mixed[50] = 2.0; h_mixed[100] = 2.0
    margin3 = np.full(200, 3.0)
    margin3[50] = 0.1   # deadlocked; [100] = 3.0 → decided
    gates_filt = lib32.detect_gates(h_mixed, margin=margin3,
                                    margin_filter=lib32.THETA_MARGIN_DEADLOCK)
    check('margin_filter: only deadlocked gate (1 of 2) returned',
          len(gates_filt) == 1, f'got {len(gates_filt)}')
    if gates_filt:
        check('margin_filter: correct gate position (t=50)', gates_filt[0].t == 50,
              f't={gates_filt[0].t}')

    # 1i. burst_summary
    bs = lib32.burst_summary(bursts_t, n_gates=3)
    check('burst_summary: n_bursts_valid=1', bs['n_bursts_valid'] == 1)
    check('burst_summary: n_burst_gates=3', bs['n_burst_gates'] == 3)
    check('burst_summary: burst_gate_frac=1.0', abs(bs['burst_gate_frac'] - 1.0) < 0.01)
    check('burst_summary: order_dist {3:1}', bs['order_dist'] == {3: 1},
          f'{bs["order_dist"]}')


# ─────────────────────────────────────────────────────────────────────────────
# 2. Carry seqA — depth-1/2 carries (no burst expected)
# ─────────────────────────────────────────────────────────────────────────────

def test_carry_seqA():
    print('\n=== 2. Carry seqA (decimal 0→150, depth-1/2 carries) ===')

    with open(CARRY33) as f:
        d = json.load(f)
    seqA = d['seqA']
    H = np.array(seqA['H'])
    carry_details = seqA['carry_details']

    gates = lib32.detect_gates(H)
    print(f'  Gates detected: {len(gates)} in {len(H)} tokens')
    sp = lib32.span_stats(gates, len(H))
    print(f'  Spans: n={sp["n_spans"]}, median={sp["median"]:.1f}, '
          f'clock_frac={sp["token_clock_frac"]:.2f}, long_frac={sp["long_span_frac"]:.2f}')

    bursts = lib32.detect_bursts(gates, H)
    valid_bursts = [b for b in bursts if b.is_valid]
    print(f'  Bursts: total={len(bursts)}, valid={len(valid_bursts)}')
    bs = lib32.burst_summary(bursts, n_gates=len(gates))
    print(f'  Burst gate frac: {bs["burst_gate_frac"]:.3f}')
    if bs['mean_intra_gap'] == bs['mean_intra_gap']:  # not nan
        print(f'  Mean intra-gap: {bs["mean_intra_gap"]:.1f} tokens')

    # find structural carry positions (decimal seqA uses 'structural' type for 9→10, 99→100)
    struct = [cd for cd in carry_details if cd['carry_type'] == 'structural']
    struct_positions = [cd['h_idx'] for cd in struct]
    print(f'  Structural carries: n={len(struct)}, positions={struct_positions}')
    # check if any burst overlaps a structural carry (depth-1/2 too shallow to burst)
    burst_positions = {g.t for b in valid_bursts for g in b.sub_gates}
    struct_in_burst = any(p in burst_positions for p in struct_positions)
    check('seqA: structural carries not in bursts (depth-1/2 too shallow)',
          not struct_in_burst,
          f'struct_positions={struct_positions}, burst_positions={sorted(burst_positions)[:5]}')


# ─────────────────────────────────────────────────────────────────────────────
# 3. Carry seqB — depth-3 carry at 999→1000 (burst expected)
# ─────────────────────────────────────────────────────────────────────────────

def test_carry_seqB():
    print('\n=== 3. Carry seqB (decimal 900→1020, depth-3 carry at 999→1000) ===')

    with open(CARRY33) as f:
        d = json.load(f)
    seqB = d['seqB']
    H = np.array(seqB['H'])
    carry_details = seqB['carry_details']

    # find 999→1000 position
    carry_999 = next((cd for cd in carry_details if cd['N'] == 999), None)
    assert carry_999 is not None
    gate_idx = carry_999['h_idx']
    print(f'  999→1000 at token idx={gate_idx}, H={H[gate_idx]:.3f}')

    # H window around the carry
    window = H[max(0, gate_idx-5): gate_idx+20]
    print(f'  H window [-5:+20]: {[f"{v:.2f}" for v in window]}')

    gates = lib32.detect_gates(H)
    print(f'  Gates detected: {len(gates)} in {len(H)} tokens')

    bursts = lib32.detect_bursts(gates, H)
    valid_bursts = [b for b in bursts if b.is_valid]
    print(f'  Bursts: total={len(bursts)}, valid={len(valid_bursts)}')

    # find the burst that includes the 999→1000 gate
    carry_burst = None
    for b in valid_bursts:
        if any(abs(g.t - gate_idx) <= 2 for g in b.sub_gates):
            carry_burst = b
            break

    check('seqB: burst detected at 999→1000', carry_burst is not None)
    if carry_burst:
        print(f'    Burst order: {carry_burst.order}')
        print(f'    Sub-gate positions: {[g.t for g in carry_burst.sub_gates]}')
        print(f'    Sub-gate H peaks: {[f"{g.H_peak:.3f}" for g in carry_burst.sub_gates]}')
        print(f'    Inter-gate gaps: {carry_burst.gaps}')
        print(f'    Trough H values: {[f"{v:.3f}" for v in carry_burst.trough_H]}')
        print(f'    Trough valid: {carry_burst.trough_valid}')
        print(f'    Clock-spaced: {carry_burst.is_clock_spaced}')
        check('seqB: burst is_valid (trough returns to baseline)', carry_burst.is_valid)
        check('seqB: doubling (order ≥ 2)', carry_burst.order >= 2,
              f'order={carry_burst.order}')
        check('seqB: all troughs valid', all(carry_burst.trough_valid),
              f'{carry_burst.trough_valid}')

    bs = lib32.burst_summary(bursts, n_gates=len(gates))
    print(f'\n  Burst summary:')
    for k, v in bs.items():
        if k not in ('order_dist',):
            print(f'    {k}: {v}')
    print(f'    order_dist: {bs["order_dist"]}')

    sp = lib32.span_stats(gates, len(H))
    print(f'\n  Span stats: median={sp["median"]:.1f}, '
          f'clock_frac={sp["token_clock_frac"]:.2f}, '
          f'long_frac={sp["long_span_frac"]:.2f}, '
          f'gate_density={sp["gate_density"]:.2f}%')


# ─────────────────────────────────────────────────────────────────────────────
# 4. Exp 37 sample — reconstruct approximate gate positions, check statistics
# ─────────────────────────────────────────────────────────────────────────────

def test_exp37_sample():
    print('\n=== 4. Exp 37 sample (5000 positions, gate vs non-gate statistics) ===')

    if not os.path.exists(EXP37_SAMPLE):
        print('  [skipped — Exp 37 sample not found]')
        return

    with open(EXP37_SAMPLE) as f:
        records = json.load(f)

    # Extract per-token statistics for gate vs non-gate positions
    gate_recs  = [r for r in records if r['is_gate']]
    ngate_recs = [r for r in records if not r['is_gate']]

    gate_margins  = [r['top2_margin'] for r in gate_recs]
    ngate_margins = [r['top2_margin'] for r in ngate_recs]
    gate_var  = [r['varentropy'] for r in gate_recs]
    ngate_var = [r['varentropy'] for r in ngate_recs]

    med_gate_margin  = float(np.median(gate_margins))
    med_ngate_margin = float(np.median(ngate_margins))
    med_gate_var  = float(np.median(gate_var))
    med_ngate_var = float(np.median(ngate_var))

    print(f'  Medians  — gate margin: {med_gate_margin:.3f}  nongate: {med_ngate_margin:.3f}')
    print(f'  Medians  — gate varentropy: {med_gate_var:.3f}  nongate: {med_ngate_var:.3f}')

    # Validate Exp 37 key findings against lib32 thresholds
    check('D7: gate median margin ≈ 0.0 (deadlock threshold)',
          med_gate_margin < lib32.THETA_MARGIN_DEADLOCK,
          f'{med_gate_margin:.3f} < {lib32.THETA_MARGIN_DEADLOCK}')
    # nongate median ≈ 2.0 (float precision: 1.9999998808 in practice)
    check('D7: nongate median margin near THETA_MARGIN_DECIDED (≥1.99)',
          med_ngate_margin >= 1.99,
          f'{med_ngate_margin:.6f} ≥ 1.99')
    check('D8: gate varentropy < nongate varentropy at same H (Exp 37 Finding 2)',
          med_gate_var < med_ngate_var,
          f'gate={med_gate_var:.3f} nongate={med_ngate_var:.3f}')

    # Check deadlock classification on gate records
    n_deadlocked = sum(1 for m in gate_margins if m < lib32.THETA_MARGIN_DEADLOCK)
    n_decided    = sum(1 for m in gate_margins if m >= lib32.THETA_MARGIN_DECIDED)
    print(f'  Gate classification: deadlocked={n_deadlocked/len(gate_margins):.1%}  '
          f'decided={n_decided/len(gate_margins):.1%}')
    check('D11: majority of gates are deadlocked (margin < 0.5)',
          n_deadlocked / len(gate_margins) > 0.5,
          f'{n_deadlocked/len(gate_margins):.1%}')


# ─────────────────────────────────────────────────────────────────────────────
# 5. burst_summary round-trip
# ─────────────────────────────────────────────────────────────────────────────

def test_burst_summary_roundtrip():
    print('\n=== 5. burst_summary round-trip ===')

    # Build known bursts: one doubling + one tripling
    from lib32 import GateEvent, BurstEvent

    def make_gate(t, H=2.0):
        return GateEvent(t=t, H_peak=H, prominence=1.5, margin=0.1,
                         margin_class='deadlocked', varentropy=3.0,
                         gate_type='T1', approach_width=2, committed_run=3)

    h = np.full(200, 0.01)
    for pos in [20, 25, 80, 85, 90]:
        h[pos] = 2.0

    gates = lib32.detect_gates(h)
    bursts = lib32.detect_bursts(gates, h)
    bs = lib32.burst_summary(bursts, n_gates=len(gates))

    print(f'  n_gates={len(gates)}, n_bursts={bs["n_bursts_valid"]}, '
          f'burst_gate_frac={bs["burst_gate_frac"]:.2f}')
    print(f'  order_dist: {bs["order_dist"]}')
    print(f'  mean_intra_gap: {bs["mean_intra_gap"]:.1f}')
    print(f'  clock_spaced_frac: {bs["clock_spaced_frac"]:.2f}')

    check('round-trip: found 2 bursts', bs['n_bursts_valid'] == 2)
    check('round-trip: order_dist has 2 (doubling) and 3 (tripling)',
          set(bs['order_dist'].keys()) == {2, 3},
          f'{bs["order_dist"]}')
    check('round-trip: clock_spaced_frac > 0.5 (gaps=5)',
          bs['clock_spaced_frac'] > 0.5, f'{bs["clock_spaced_frac"]:.2f}')


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    test_synthetic()
    test_carry_seqA()
    test_carry_seqB()
    test_exp37_sample()
    test_burst_summary_roundtrip()
    print('\nDone.')
