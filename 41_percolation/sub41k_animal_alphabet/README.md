# Sub-41k — Animal Alphabet: Orthographic × Categorical Intersection

*Prospecting run 2026-06-15. Motivated by the Pasapalabra observation (4o produces
elephant for letter A, entropy spikes, model neglects the orthographic rule) and the
"clusters of fossilization" framing.*

*This sub-experiment is explicitly exploratory. No predictions were pre-registered
before running.*

---

## The probe

```
Let us find and describe an animal for each letter of an alphabet:
A - antelope, slender and agile,
B - bear, strong and furry,
C - cat, curious and quiet,
...
Z - zebra, striped and grazing,
```

Each entry demands two simultaneous constraints:

**Orthographic automaton:** the animal must start with the given letter.

**Categorical automaton:** the word must be a real animal name known to the model
from its training distribution.

Unlike the birthday probe, neither constraint is derivable from the in-context
sequence alone — both require knowledge compiled from training. The orthographic
constraint is explicit (the letter is given: "B -") but the specific animal satisfying
it requires world knowledge. This is the structure of Pasapalabra, scaled down to a
fixed 26-entry sequence.

**Control (rotated text):** same template with animals shifted one position — A gets
B's animal, B gets C's, etc. Every animal violates the orthographic constraint by
construction. This tests whether the model resists wrong-letter animals and whether
its predictions follow the letter or the semantic context.

---

## Animals and difficulty

| difficulty | letters |
|---|---|
| easy (well-known animals) | A B C D E F G H L M O P R S T W Z |
| hard (rare or unfamiliar) | I J K N Q U V X Y |

"Hard" is defined by animal familiarity in the training distribution, not by letter
frequency. K=kangaroo and Y=yak are familiar; I=ibis and X=xenops are not.

---

## Results

*Run 2026-06-15. Device: CUDA. Models: Pythia-70M, Pythia-160M. Checkpoints:
step1000, step4000, step143000. Texts: correct (26 entries), rotated (control).*

### Summary table

| model | step | text | H_anim | H_easy | H_hard | orth | orth_easy | orth_hard | H_adj |
|---|---|---|---|---|---|---|---|---|---|
| 70M | step1000 | correct | 7.036 | 6.484 | 8.077 | 0.04 | 0.06 | 0.00 | 8.212 |
| 70M | step4000 | correct | 7.051 | 6.510 | 8.072 | 0.00 | 0.00 | 0.00 | 7.540 |
| 70M | step143000 | correct | 6.085 | 5.726 | 6.763 | 0.35 | 0.41 | 0.22 | 7.569 |
| 70M | step1000 | rotated | 7.064 | 7.260 | 6.695 | 0.15 | 0.18 | 0.11 | 8.225 |
| 70M | step4000 | rotated | 6.994 | 7.071 | 6.849 | 0.27 | 0.29 | 0.22 | 7.656 |
| 70M | step143000 | rotated | 6.826 | 7.119 | 6.273 | 0.46 | 0.47 | 0.44 | 7.638 |
| 160M | step1000 | correct | 8.159 | 7.775 | 8.886 | 0.00 | 0.00 | 0.00 | 8.148 |
| 160M | step4000 | correct | 5.447 | 4.978 | 6.332 | 0.54 | 0.59 | 0.44 | 7.263 |
| 160M | step143000 | correct | **3.159** | 2.948 | 3.558 | **0.73** | 0.71 | 0.78 | 6.753 |
| 160M | step1000 | rotated | 8.180 | 8.186 | 8.169 | 0.23 | 0.18 | 0.33 | 8.189 |
| 160M | step4000 | rotated | 6.550 | 6.994 | 5.712 | **0.85** | 0.88 | 0.78 | 7.332 |
| 160M | step143000 | rotated | 5.267 | 5.993 | 3.894 | 0.54 | 0.65 | 0.33 | 6.702 |

`orth` = fraction of entries where top-1 predicted token starts with the correct letter.
`H_adj` = mean surprisal at the first adjective token.

### Per-letter detail at step143000 — 160M correct text

| L | animal | easy | H | orth | top-1 predicted |
|---|---|---|---|---|---|
| A | antelope | easy | 10.509 | Y | ' A' |
| B | bear | easy | 3.691 | N | **' lion'** |
| C | cat | easy | 4.125 | N | **' lion'** |
| D | dog | easy | 1.719 | Y | ' dog' ✓ |
| E | elephant | easy | 3.492 | N | **' sheep'** |
| F | fox | easy | 3.204 | N | **' lion'** |
| G | goat | easy | 2.479 | N | **' lion'** |
| H | horse | easy | 1.552 | Y | ' horse' ✓ |
| I | ibis | hard | 3.973 | N | **' lion'** |
| J | jaguar | hard | 2.818 | Y | ' j' |
| K | kangaroo | hard | 0.877 | Y | ' k' |
| L | lion | easy | 2.001 | Y | ' l' |
| M | monkey | easy | 1.540 | Y | ' m' |
| N | newt | hard | 7.575 | Y | ' n' |
| O | owl | easy | 1.041 | Y | ' ow' |
| P | parrot | easy | 4.146 | Y | ' pony' |
| Q | quail | hard | 1.800 | Y | ' qu' |
| R | rabbit | easy | 1.624 | Y | ' rat' |
| S | snake | easy | 3.229 | Y | ' s' |
| T | tiger | easy | 0.743 | Y | ' tiger' ✓ |
| U | urchin | hard | 4.685 | N | **' lion'** |
| V | viper | hard | 3.183 | Y | ' v' |
| W | wolf | easy | 2.344 | Y | ' w' |
| X | xenops | hard | 6.441 | Y | ' x' |
| Y | yak | hard | 0.668 | Y | ' y' |
| Z | zebra | easy | 2.683 | Y | ' z' |

---

## Findings

### Finding 1: 160M learns the probe rapidly; 70M barely moves

160M H_animal: 8.16 → 5.45 → 3.16 across checkpoints. Orthographic accuracy:
0.00 → 0.54 → 0.73. The model is acquiring the letter→animal mapping across
the step1000→step4000 and step4000→step143000 windows.

70M H_animal: 7.04 → 7.05 → 6.09. Orthographic accuracy: 0.04 → 0.00 → 0.35.
Almost no progress in the first two windows; modest improvement by step143000.
At step4000, orth_acc actually reaches zero — the model's top-1 prediction never
starts with the correct letter. 70M is not acquiring the letter→animal mapping
at these checkpoints.

### Finding 2: The rotated control reveals the orthographic automaton overfiring

160M step4000: orth_acc = 0.54 on the correct text, but **0.85 on the rotated text**.

When the text says "A - bear" (wrong animal), the model's top-1 prediction still
starts with 'A' 85% of the time. The orthographic automaton (letter position →
first-letter constraint) is so strongly activated at step4000 that it overrides the
contextual animal name. The model refuses to predict the wrong-letter animal and
defaults to something starting with the correct letter — even when that something
may not be the right animal.

By step143000 this inverts: correct=0.73, rotated=0.54. The model has now learned
specific animal-letter pairings well enough that it no longer needs to rely purely
on the orthographic template; in the rotated text it partially follows the wrong
contextual animal and its orth_acc drops.

The step4000 overfiring pattern is the inverse of the 4o Pasapalabra failure: where
4o's semantic automaton overrides orthographic (elephant for A), 160M at step4000
has an orthographic automaton so strong it overrides semantic context. The two
automata cross dominance between step4000 and step143000.

### Finding 3: "lion" is the canonical animal attractor

At 160M step143000, seven positions predict " lion" as the top-1 animal: B, C, F,
G, I, and U. Additionally, E predicts " sheep". These are entries where the model
has no strongly fossilized letter→animal mapping and falls into the nearest semantic
attractor: "lion" as the generic default animal for an alphabet game.

This is the Pasapalabra failure mode at small scale. The fossilized animal attractor
(lion) overrides the orthographic constraint (B should give bear, C should give cat).
The entries that produce lion are not random — they are specifically the ones where
the model has no compiled (letter, animal) pair. The non-fossilized positions are
pulled toward the dominant fossilized animal cluster.

### Finding 4: Three tiers of fossilization — specific, onset, pulled

At 160M step143000, entries fall into three groups:

**Tier 1 — specific animal known:** D→dog (H=1.72), H→horse (H=1.55), T→tiger
(H=0.74), O→owl (H=1.04), M→monkey (H=1.54), K→kangaroo (H=0.88). The model
predicts the exact animal or its onset with low surprisal. Both constraints fully
compiled.

**Tier 2 — onset correct, animal unknown:** J→' j', L→' l', V→' v', W→' w',
X→' x', Y→' y', Z→' z', Q→' qu'. The model knows the correct first letter but
cannot specify the animal. Orthographic automaton active, categorical automaton absent.

**Tier 3 — pulled to lion:** B→lion, C→lion, F→lion, G→lion, I→lion, U→lion,
E→sheep. The categorical attractor (canonical alphabet animal) overrides the
orthographic constraint. Both automata are absent; only the attractor remains.

Notably, several "hard" letters (K=0.877, Y=0.668, Q=1.800) have lower H than
several "easy" letters (B=3.691, C=4.125, E=3.492). The easy/hard classification
by animal familiarity inverts at the level of orth_acc: hard orth=0.78, easy
orth=0.71. The reason: hard letters have no strong animal attractor to override
the orthographic constraint. Kangaroo's absence as an attractor is orthographically
safer than bear's wrong dominance over B.

### Finding 5: H_adj stays high everywhere

H_adj (mean surprisal at the first adjective) is 6.75–8.21 across all conditions
at all checkpoints. It barely drops between step1000 and step143000 (8.15→6.75 for
160M correct). The model is not acquiring the animal→adjective association at these
training steps — the description words remain near-unpredictable throughout.

This distinguishes two sub-problems within the probe: the letter→animal mapping
(partially acquired at 160M step143000) and the animal→description mapping (not
acquired). The probe has a natural two-tier structure — first animal, then adjectives
— and only the first tier shows evidence of fossilization within our checkpoint range.

---

## Interpretation

The animal alphabet probe is a direct instantiation of the "clusters of fossilization
in the problem space" picture. At step143000, 160M has fossilized some letter→animal
pairs (D, H, T, O), partially fossilized others (onset only: K, Y, Z), and left the
remainder non-fossilized (B, C, E, F, G, I, U — pulled to lion).

The rotated control's step4000 overfiring (orth=0.85 despite wrong animals) shows
the orthographic automaton becoming active before the specific pairings are compiled.
The model first learns "this slot needs an A-animal" (template/position awareness)
and later learns "this slot needs antelope specifically" (pair-specific knowledge).
The two stages are at least partially dissociated.

The canonical attractor "lion" playing the role that "elephant" played for 4o
confirms the structural prediction: when the two automata don't jointly specify an
answer, the model falls to the strongest single-automaton solution available —
whichever animal is most strongly associated with "animal alphabet" contexts in
the training distribution.

---

## What this leaves open

**Which specific pairings fossilize first?** With denser checkpoints between step1000
and step4000 for 160M, it would be possible to track the order in which individual
letter→animal pairs are acquired. The prediction is that high-frequency pairs (dog,
cat, bear, horse) fossilize before low-frequency ones (xenops, ibis).

**Why does 70M fail at step4000 (orth=0.00)?** 70M's orthographic accuracy goes
to zero at step4000 — lower than step1000. This may reflect the model learning the
template structure (recognising this is an animal-list context) and defaulting to a
single repeated animal rather than tracking the letter constraint.

**The lion attractor.** Identifying why lion specifically dominates (rather than cat,
dog, or bear) would require checking what animal-alphabet text looks like in the
training corpus. Lion may simply be the most frequent "example animal" in educational
or encyclopaedic text.

**Description fossilization timeline.** H_adj barely moves within our checkpoint
range. Does it ever drop? A sweep with checkpoints beyond step143000 would show
whether the animal→description mapping eventually compiles, and whether it follows
a similar two-tier structure (common descriptions first).

---

## Files

```
sub41k_animal_alphabet/
    README.md              — this file
    animal_alphabet.py     — script
    results/
        animal_alphabet.json   — per-letter H, orth, top-1 for all conditions
```
