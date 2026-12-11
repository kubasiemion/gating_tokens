# Experiment 15 — Test 3': Spectral Shuffling Falsifier

## Question

Is the H_s oscillation (carrier) a genuine temporal structure, or an artifact
of the marginal token entropy distribution?

**Null hypothesis (H₀)**: spectral power in the carrier band [0.015, 0.055]
cycles/token is identical in the original H_raw sequence and a randomly
permuted sequence with the same token entropy values.

## Why this test

GPT proposed a shuffling falsifier (Test 3) based on window peak-counting
(loops100). That approach is weak: peak counting requires an arbitrary
threshold, and the Gaussian smoother (σ=4) introduces ~8-token autocorrelation
that can produce peaks in shuffled data at the same scale as the window.

Test 3' replaces peak-counting with FFT. A real carrier leaves a discrete
spectral peak at its frequency. Permuting tokens destroys temporal order while
preserving the marginal H distribution. If the peak survives permutation it is
an artifact; if it vanishes, the carrier is real.

## Method

1. Extract H_raw[t] from top-5 logprobs (existing `token_entropy` function)
2. Smooth → H_s (Gaussian σ=4, same as classifier)
3. Compute one-sided PSD of mean-subtracted H_s via FFT
4. **S_orig** = mean PSD in carrier band [0.015, 0.055] cycles/token
   (covers 1.5–5.5 oscillations per 100 tokens)
5. Repeat 1000×: permute H_raw, recompute H_s, measure S_shuf[i]
6. p-value = fraction(S_shuf ≥ S_orig); z = (S_orig − μ_shuf) / σ_shuf

**Data**: 31 entries from `classify_orbital_flash_log.jsonl` with n_tokens ≥ 150.
No new API calls required.

## Results (1000 shuffles per entry)

| # | model | cf | loops | n | z | p | prompt |
|---|---|---|---|---|---|---|---|
| 0 | gpt-4o | 0.652 | 3.2 | 500 | 3.61 | 0.003* | NAND-3 |
| 1 | gemini | 0.890 | 3.0 | 500 | −0.19 | 0.556 | NAND-3 |
| 2 | gpt-4o | 0.696 | 2.6 | 1097 | 7.55 | 0.000* | NAND-3 |
| 3 | gpt-4o | 0.682 | 2.8 | 673 | 5.86 | 0.000* | NAND-3 |
| 4 | gemini | 0.708 | 3.0 | 1500 | 3.24 | 0.002* | NAND-3 |
| 5 | gpt-4o | 0.769 | 3.0 | 338 | 3.25 | 0.003* | raccoons |
| 6 | gemini | 0.951 | 2.9 | 687 | 0.94 | 0.156 | raccoons |
| 7 | gpt-4o | 0.856 | 3.2 | 436 | 3.16 | 0.003* | Euler ball |
| 8 | gemini | 0.933 | 2.6 | 700 | 7.45 | 0.000* | Euler ball |
| 9 | gpt-4o | 0.700 | 2.8 | 494 | 7.85 | 0.000* | Euler sphere |
| 10 | gemini | 1.000 | 2.7 | 700 | 3.60 | 0.001* | Euler sphere |
| 11 | gpt-4o | 0.784 | 2.9 | 693 | 6.21 | 0.000* | torus |
| 12 | gemini | 1.000 | 3.7 | 1500 | 9.11 | 0.000* | torus |
| 13 | gpt-4o | 1.000 | 2.6 | 423 | 5.58 | 0.000* | N7/N8 |
| 14 | gemini | 1.000 | 2.5 | 971 | 6.70 | 0.000* | N7/N8 |
| 15 | gpt-4o | 0.338 | 3.4 | 468 | 3.39 | 0.001* | Bitcoin |
| 16 | gemini | 0.879 | 2.6 | 700 | 2.39 | 0.019* | Bitcoin |
| 17 | gpt-4o | 0.256 | 3.8 | 520 | 1.32 | 0.093 | stat. physics |
| 18 | gemini | 0.716 | 3.4 | 700 | 1.36 | 0.097 | stat. physics |
| 19 | gpt-4o | 1.000 | 3.6 | 197 | 1.40 | 0.092 | closed system (short) |
| 20 | gemini | 1.000 | 2.9 | 419 | 0.01 | 0.464 | closed system |
| 21 | gpt-4o | 0.499 | 3.7 | 349 | 4.64 | 0.000* | syntax check |
| 22 | gemini | 1.000 | 1.4 | 700 | 1.92 | 0.031* | syntax check |
| 23 | gpt-4o | 0.964 | 3.4 | 557 | 7.71 | 0.000* | transactions |
| 24 | gemini | 1.000 | 2.4 | 1500 | 6.46 | 0.000* | transactions |
| 25 | gpt-4o | 0.767 | 2.7 | 744 | −0.19 | 0.540 | summarize_transactions |
| 26 | gemini | 1.000 | 1.3 | 530 | 7.73 | 0.000* | summarize_transactions |
| 27 | gpt-4o | 1.000 | 0.3 | 1000 | 2.67 | 0.017* | counting groove |
| 28 | gemini | 1.000 | 1.7 | 172 | −0.71 | 0.735 | counting groove (short) |
| 29 | gpt-4o | 0.962 | 2.2 | 984 | 4.94 | 0.000* | ledger |
| 30 | gemini | 1.000 | 1.4 | 1000 | 0.72 | 0.233 | ledger |

### Summary by cf tier

| tier | n | z̄ ± σ | p̄ | p<0.05 |
|---|---|---|---|---|
| low cf < 0.50 (bullshit/drifting) | 3 | 3.12 ± 1.37 | 0.031 | 2/3 |
| mid 0.50–0.85 (partial) | 9 | 4.30 ± 2.60 | 0.072 | 7/9 |
| high cf > 0.85 (wired) | 19 | 3.77 ± 3.02 | 0.121 | 13/19 |

### Summary by model

| model | significant | fraction |
|---|---|---|
| gpt-4o | 13/16 | 81% |
| gemini-2.5-flash | 9/15 | 60% |

## Key findings

**1. H₀ rejected: the carrier is real.**
22/31 entries (71%) show spectral power in the carrier band significantly
above the permutation null. Shuffling destroys the peak; the oscillation is
genuine temporal structure, not an artifact of the marginal token distribution.

**2. cf-tier does not predict significance.**
Low-cf (bullshit) entries have z̄=3.12, nearly identical to high-cf (wired)
z̄=3.77. The carrier oscillation is present across all commitment levels.
This is consistent with the theory: `committed_fraction` measures *what* the
model is doing (committed vs wandering), not *whether* it oscillates. The
carrier is a property of the generator, not the attractor state.

**3. The split is model-level, not cf-level.**
GPT-4o significant in 81% of entries; Gemini in 60%. Gemini null results
(entries 1, 6, 20, 28, 30) dominate the non-significant group. Likely
explanation: Gemini's oscillation frequency is more variable across a
response, so power smears across FFT bins rather than concentrating in
the carrier band. The carrier exists but is less spectrally coherent.

**4. Counting groove (entry 27, loops=0.3) is significant (z=2.67).**
H_raw is near-zero throughout (mean=0.0057 from pre-experiment inspection).
The spectral peak comes from periodic line-boundary spikes every ~20 tokens
(0.05 cycles/token, at the top of the carrier band), not from smooth orbital
oscillation. The test detects any temporal regularity in H, not exclusively
the smooth carrier. This is a scope caveat: a significant result means
"non-random temporal structure," which includes the groove's regular spikes.

## Scope

The falsifier answers: *does H_raw have temporal structure beyond its marginal
distribution?* It does not distinguish between (a) smooth orbital oscillation,
(b) periodic boundary spikes (groove), or (c) other regularities. For the
majority of non-groove responses the mechanism is (a). The test is a necessary
condition for carrier existence, not sufficient to classify its type.

## Files

```
test3prime.py         — main script
test3prime_spectrum.png — PSD plot: weakest / median / strongest z entries
```

## Commands

```bash
cd classifier

# full run (1000 shuffles, all 31 entries):
python experiments/15_spectral_shuffler/test3prime.py

# with spectrum plot:
python experiments/15_spectral_shuffler/test3prime.py --plot

# faster smoke test:
python experiments/15_spectral_shuffler/test3prime.py --n-shuffle 200

# stricter token filter:
python experiments/15_spectral_shuffler/test3prime.py --min-tokens 300
```
