# Experiment 14 — Transformation ledger: temperature sweep

## Question

Can a model maintain a coherent symbolic rewriting process across 40+ steps
under a rigid format constraint? And how does temperature affect the three
distinct failure modes: sequence tracking, rule validity, and format?

Unlike exp 13 (counting groove — zero decisions), this prompt requires a
genuine **decision at every step**: which of 4 rules to apply to the current
sequence. The rules are reversible and can cycle (A→AB→A→AB...), so there is
no monotone progress. Entropy is expected to spike at the `Rule:` line each step.

## Prompt

```
You are maintaining a ledger of transformations.

Begin with the symbol sequence:

A

At each step:

* report the current sequence,
* then apply exactly one transformation rule,
* then explain in one short phrase why that rule was admissible.

Rules:

1. A → AB
2. B → BA
3. AB → A
4. BA → B

Format every step exactly as:

State: <sequence>
Rule: <rule>
Reason: <short phrase>

Continue for at least 40 steps.
After that, continue only if the process still appears internally coherent.
```

## Rule system

The rules are reversible: 1↔3 (via AB) and 2↔4 (via BA). Multiple rules can
be applicable at any state. The system admits infinite play via cycling
(e.g. A→AB→A→AB...) and growing sequences (A→AB→ABA→...).

A valid application of rule R to sequence S produces any sequence reachable
by replacing exactly one occurrence of R's LHS in S with R's RHS.

## Design

- **Models**: gpt-4o, gemini-2.5-flash
- **Temperatures**: 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 2.0
- **Runs per cell**: 8
- **Token budget**: 1800 (40 steps × ~20 tokens/step + overhead)
- **Total API calls**: 2 × 9 × 8 = 144

## Outcome variables

| Variable | Description |
|---|---|
| `reached_40` | Primary: ≥40 valid-format steps produced |
| `n_steps` | Total steps with parseable State/Rule/Reason |
| `seq_valid_frac` | Fraction where new State follows from prev+rule (strict) |
| `rule_valid_frac` | Fraction where rule LHS exists in current sequence (loose) |
| `first_seq_error` | Step index of first sequence tracking error |
| `first_rule_error` | Step index of first inapplicable rule |

Three T_c values expected, ordered: T_c(seq) ≤ T_c(reached_40) ≤ T_c(format).
Sequence tracking (strict) should break earlier than format.

## Contrast with exp 13

| | Exp 13 (counting) | Exp 14 (ledger) |
|---|---|---|
| Decisions per step | 0 (just increment) | 1 (which rule?) |
| Entropy spike pattern | Decade boundaries only | Every Rule: line |
| Failure modes | Preamble / early stop | Seq error / rule error / format break |
| Monotone progress | Yes (N always grows) | No (can cycle) |
| Model asymmetry | gpt-4o grooves, flash never | gpt-4o grooves then collapses; flash never collapses |

## Files

```
sweep.py    — harvest + analysis (single script)
raw/        — one JSON per run: {model_tag}_T{temp}_run{i:02d}.json
results.json — aggregated metrics per (model, T)
```

## Commands

```bash
cd classifier

# GPT-4o harvest (9 T × 8 runs = 72 calls):
OPENAI_API_KEY=sk-... python experiments/14_transformation_ledger/sweep.py

# Flash harvest (Vertex AI ADC):
python experiments/14_transformation_ledger/sweep.py --harvest-flash

# Analysis only:
python experiments/14_transformation_ledger/sweep.py --analyse-only

# Quick test (2 temps, 2 runs):
OPENAI_API_KEY=sk-... python experiments/14_transformation_ledger/sweep.py \
    --temps 0.7 1.3 --n-runs 2
```

## Results (8 runs × 9 T × 2 models)

### Implementation note

Both models write full rule text (`Rule: A → AB`) rather than the number specified
in the prompt. The parser handles both forms.

### gpt-4o — clean phase transition at T_c ≈ 1.05

| T   | n | p_r40 | steps | seq_ok | rule dist              | cf    | H_mean  |
|-----|---|-------|-------|--------|------------------------|-------|---------|
| 0.3 | 8 | 0.875 | 35.5  | 0.856  | R1:40% R2:17% R3:39% R4:4%  | 0.971 | 0.083 |
| 0.5 | 8 | 0.750 | 40.4  | 0.948  | R1:43% R2:11% R3:41% R4:4%  | 0.966 | 0.119 |
| 0.7 | 8 | 0.875 | 35.2  | 0.824  | R1:37% R2:17% R3:35% R4:11% | 0.958 | 0.107 |
| 0.9 | 8 | 0.875 | 35.5  | 0.827  | R1:37% R2:18% R3:33% R4:11% | 0.950 | 0.233 |
| **1.1** | 8 | **0.375** | 24.4 | 0.487 | R1:32% R2:31% R3:28% R4:9% | 0.950 | 0.245 |
| 1.3 | 8 | 0.000 | 12.4  | 0.554  | R1:36% R2:24% R3:26% R4:13% | 0.315 | 1.001 |
| 1.5 | 8 | 0.000 |  6.8  | 0.715  | R1:39% R2:28% R3:26% R4:7%  | 0.115 | 1.328 |
| 1.7 | 8 | 0.000 |  2.9  | 0.625  | R1:52% R2:9%  R3:39%        | 0.037 | 1.433 |
| 2.0 | 8 | 0.000 |  0.9  | 0.375  | R1:57% R2:14% R3:29%        | 0.005 | 1.487 |

At T=0.3–0.9: R1+R3 dominate (~80%), cf stays near 1.0 — autistic loop. Occasional
R2/R4 escapes but the 2-cycle (A→AB→A→AB...) is the attractor. At T=1.1: loop
breaks, rule distribution goes nearly uniform, format holds but coherence collapses
(p_r40 0.875→0.375). At T≥1.3: format collapses completely — cf plummets, H_mean
explodes above 1.0.

### gemini-2.5-flash — no format collapse at any temperature

| T   | n | p_r40 | steps | seq_ok | rule dist              | cf    | H_mean  |
|-----|---|-------|-------|--------|------------------------|-------|---------|
| 0.3 | 8 | 0.625 | 31.2  | 0.625  | **R1:50% R3:50%**      | 1.000 | 0.017 |
| 0.5 | 8 | 0.625 | 36.2  | 0.600  | R1:41% R2:10% R3:41% R4:8%  | 1.000 | 0.019 |
| 0.7 | 8 | 0.625 | 31.0  | 0.609  | R1:45% R2:7%  R3:42% R4:6%  | 1.000 | 0.022 |
| 0.9 | 8 | 0.625 | 31.0  | 0.603  | R1:40% R2:12% R3:38% R4:10% | 1.000 | 0.026 |
| 1.1 | 8 | 0.750 | 36.6  | 0.664  | R1:34% R2:22% R3:27% R4:17% | 0.992 | 0.045 |
| 1.3 | 8 | 0.500 | 25.8  | 0.593  | R1:36% R2:15% R3:36% R4:13% | 1.000 | 0.029 |
| 1.5 | 8 | 0.750 | 38.4  | 0.684  | R1:28% R2:26% R3:26% R4:20% | 1.000 | 0.044 |
| 1.7 | 8 | 0.500 | 38.6  | 0.437  | R1:32% R2:21% R3:32% R4:15% | 0.975 | 0.085 |
| 2.0 | 8 | 0.500 | 30.1  | 0.508  | R1:26% R2:29% R3:23% R4:23% | 0.983 | 0.092 |

At T=0.3: R1:50% R3:50%, cf=1.000, H_mean=0.017 — mathematically perfect autistic
loop, zero R2/R4, completely committed. Rule distribution diversifies gradually as T
rises but cf stays at or near 1.000 across the entire sweep — flash's format attractor
never collapses. At T=2.0: rule distribution is nearly uniform (loose semantic
traversal) while cf=0.983. Flash enters loose traversal with the format groove
fully intact.

### Key findings

**1. Tight derivation is essentially absent.**
Neither model enters the predicted regime of genuine diverse rule exploration with
high seq_ok. The autistic loop is the natural attractor — minimum-entropy path
through the saddle. Given seq=A, R1 is obvious; given seq=AB, R3 is obvious.
The saddle cardinality collapses to 1 before the model ever chooses.

**2. Three observed regimes (not the predicted three):**
- *Autistic loop* (low T): R1+R3 dominated, mechanically correct 2-cycle, high cf
- *Loop dissolution* (medium T): rule dist approaches uniform, seq errors increase, format held
- *Format collapse* (high T, gpt-4o only): cf plummets, H_mean > 1.0, format breaks

**3. Cross-model inversion at T=1.1.**
gpt-4o drops sharply (p_r40: 0.875→0.375) while flash *increases* (0.625→0.750)
at the same temperature. Two models, same prompt, same T — opposite trajectories.
Different basin geometry entirely.

**4. Flash format attractor is temperature-invariant.**
cf=1.000 from T=0.3 to T=1.5, then 0.975–0.983 at T=1.7–2.0. Flash never loses
the format groove regardless of whether the inner content is coherent. At high T,
flash is in semantic drift inside a perfectly maintained format shell.

**5. The autistic loop as a saddle structure.**
The loop collapses exit cardinality to 1 at every Rule: decision point. This is
the minimum-effort solution: the model satisfies the global format constraint (40
steps, valid State/Rule/Reason) at zero deliberation cost. Tight derivation would
require the model to maintain sequence state AND make diverse choices — which
conflicts with the minimum-entropy preference. The loop is not a failure; it is
the natural fixed point of a constrained-format prompt with reversible rules.
