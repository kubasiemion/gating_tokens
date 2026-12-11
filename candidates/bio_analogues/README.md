# bio_analogues — Biological precursors of the Analogy Engine

*Stub — 2026-04-17 · classifier/experiments/bio_analogues/*

---

## Warning

This is an abyss-adjacent conjecture file. The P1 architecture (search,
verification, commitment, fossilization) is general enough to fit anything
that does approximate pattern matching. Everything that follows should be
treated as a falsification target, not an illustration. An analogy that
cannot be falsified is decoration.

---

## The continuity argument

If the Transformer is an Analogy Engine and proto-language predates
communication, then the substrate for analogy — finding productive conjugacies
and reusing them — must predate neurons. The question is not whether biological
precursors exist but which ones are precise enough to say something.

Two candidates survive the decoration filter.

---

## Candidate 1: RNA polymerase pausing

**The analogy.** RNAP during transcription initiation searches the DNA sequence
for promoter recognition, probes, sometimes aborts (abortive initiation), and
eventually commits to productive elongation. Once committed, it runs at a
different rate — faster, more uniform — than during the search phase.

- Initiation/search = deep_vacuum: high entropy, many probe attempts, no
  committed wiring
- Promoter escape = state transition: the fossilization event
- Productive elongation = wired_tight: committed, uniform, fast

**The measurable prediction.** If this mapping is real, RNAP pause site
distributions along well-characterized genes should show a characteristic
period during elongation — the analogue of T_c. Pausing is not random;
it concentrates at specific sequence features (backtracking sites, nascent
RNA structure). The question is whether the *inter-pause interval* has a
characteristic frequency, and whether that frequency is universal across
genes and organisms the way T_c is universal across languages.

**Data:** RNAP pausing profiles are available from NET-seq and RNAPII
ChIP-seq experiments (e.g., Churchman & Weissman 2011, Mayer et al. 2017).
The analysis would be: compute inter-pause intervals across many genes,
ask whether the distribution has a characteristic peak, compare across
organisms.

**Falsification:** if inter-pause intervals are exponentially distributed
(memoryless, no characteristic period), the analogy is decoration. If there
is a characteristic period, the next question is whether it maps onto a
verifiable syntactic unit in the gene sequence.

---

## Candidate 2: VDJ recombination + clonal selection

**The analogy.** This one is not loose. The P1 architecture is:
- Portfolio of boxed models (pre-trained, encapsulated)
- Brute-force search over wirings
- Deficit scoring
- Cliff pruning to contender pool
- Fossilization of the winner
- Succession when the environment changes

VDJ recombination + clonal selection is:
- Portfolio of naive B/T cells (combinatorially generated, encapsulated
  receptor configurations)
- Brute-force search over binding configurations (affinity maturation)
- Deficit scoring = binding affinity to antigen
- Cliff pruning = clonal selection threshold (only high-affinity clones expand)
- Fossilization = clonal expansion + memory cell formation
- Succession = new antigen challenge rewires the dominant clone

The ghost finding from the companion paper maps directly: a B-cell with an
untrained variable region (structural capacity but no trained representation)
performs comparably to a trained cell on familiar antigens but collapses on
novel ones. Memory cells are fossilized wirings. Somatic hypermutation is
incremental wiring extension.

**The measurable prediction.** The companion paper's F18 (contender pool is
existential) predicts that immune systems with narrower naive repertoires
(fewer contender pool members) should show faster initial response but
catastrophic failure on novel pathogens — exactly what is observed in
immunodeficiency and in bottlenecked populations.

F12 (lateral detection) predicts that cross-reactive antibodies (recognizing
a novel antigen through structural similarity to a familiar one) should be
present in the early response *before* the new antigen's specific epitope
is resolved. This is original antigenic sin — documented, controversial in
interpretation, but the architecture predicts it cleanly.

**Falsification:** the architecture predicts that cliff pruning policy affects
succession outcomes. Aggressive pruning of low-affinity clones early in the
response should impair the system's ability to handle antigen variants. This
is testable in adoptive transfer experiments.

---

## What is not a candidate (currently)

**The ribosome.** The codon is a verifiable unit but there is no uncommitted
state — every codon resolves. The full state spectrum requires a system that
generates as well as verifies. The ribosome only generates under instruction.
Ribosomal pausing at rare codons is interesting (see RNA polymerase above)
but the analogy is to wired_tight modulation, not to the full architecture.

**Epigenetic inheritance.** Methylation as fossilized wiring is tempting but
the timescale mismatch (generations vs. real-time inference) makes the
falsification hard to separate from standard inheritance mechanisms.

**Everything else.** If you find yourself saying "X searches, commits, and
retains — just like P1," stop. That describes all of biology. The filter is:
does the system have a measurable *verification unit* with a characteristic
period, analogous to T_c? And is that period universal within the system
the way T_c is universal within Language?

---

## Next steps (if ever)

1. Pull NET-seq pause data for 3-5 well-characterized human genes. Compute
   inter-pause interval distribution. Ask: is there a characteristic period?
2. Check original antigenic sin literature for the lateral detection signature:
   cross-reactive early response before epitope-specific response.
3. Do not proceed further until (1) or (2) produces a number.

---

## Files

```
README.md    this file; all that exists until a number appears
```
