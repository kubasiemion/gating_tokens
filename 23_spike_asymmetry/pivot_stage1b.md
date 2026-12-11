# Exp 23 — Stage 1b Pivot

## What held

Both S1 and S2 hold — in different regime populations.

S1 (spectral concentration) holds in committed responses (p=0.010). Post-gate
H is more spectrally concentrated — the oscillation becomes more clock-like
after the synchronization event.

S2 (carrier-period ACF) holds in leisure responses (p<0.0001). Post-gate H
shows stronger autocorrelation at carrier-period lags — the carrier rhythm is
more visible after the gate token.

S3 (dH/dt variance) is an artifact and uninformative. Gate tokens are local
maxima; the post-window descent inflates dH/dt variance mechanically.

## The dissociation and its interpretation

The dissociation is not noise. The regime split is computed from H(t) itself
(committed_frac from Otsu threshold), not from unreliable file labels. The two
measures respond to the same event — a gate token synchronization — but pick
up different downstream consequences depending on where in the phase portrait
the trajectory is.

**Committed regime (S1):** A trajectory with a sense of purpose knows where to
go next. After synchronization, the agenda filters the exits. The fibers agree
and execute against a constrained target. The post-gate oscillation becomes
more regular — the carrier is still there but agenda structure is imposed on
top of it, concentrating spectral power. Lower spectral entropy = the rhythm
is purposeful.

**Leisure regime (S2):** A wanderer hesitates. After synchronization, the
fibers agree briefly, then immediately start ranging again — but without an
agenda to impose structure, the only remaining pattern is the carrier itself.
The carrier-period autocorrelation is *more visible* in leisure precisely
because nothing is suppressing it. The carrier is the naked rhythm of a
trajectory with no destination.

The two signals are not measuring competing phenomena. They are the same
synchronization event read through different filters:

- S1 reads the agenda's grip on the post-gate trajectory.
- S2 reads the carrier's visibility when that grip is absent.

A purposeful trajectory suppresses the naked carrier by writing agenda
structure over it. S1 detects that writing. A wandering trajectory exposes
the carrier by having nothing to write. S2 detects that exposure.

## What this changes

The original conjecture (post-gate H more structured than pre-gate) is
confirmed — but "structured" means different things in different regimes.
In committed generation, structure = spectral concentration around agenda-
consistent frequencies. In leisure generation, structure = the carrier period
becoming the dominant pattern.

The single-measure framing (one asymmetry metric for all gate tokens) was
wrong. The post-gate signal is regime-dependent because what synchronization
*does* depends on what the trajectory is doing: an agenda-driven trajectory
uses the synchronization to commit; an agenda-free trajectory just rides the
carrier to the next hesitation.

## What Stage 2 should test

**The suppression prediction.** If committed generation suppresses the naked
carrier (S2 weaker in committed), we should see S2 *anti-correlated* with
committed_frac across responses. Test: Spearman correlation between
committed_frac and mean S2 delta across gate tokens per response. Prediction:
negative (more committed → carrier less visible post-gate).

**RTX layer resolution.** The dissociation has a natural layer-depth
interpretation: the agenda grip (S1) should emerge at the same depth where
the regime distinction first appears (~45% stack depth). The naked carrier
(S2) should be visible at shallower layers where the carrier exists but
before the regime distinction forms. If the dissociation is real at the
H(t) level, it should be traceable layer by layer on the RTX machine.

**Effect size at crossing events.** The current analysis pools all gate
tokens regardless of whether they coincide with a regime transition. The
dissociation should be sharpest at U→C crossings (where agenda is first
imposed) and C→U crossings (where it is released). This requires the
nn_p crossing data from the consolidated logs, not the raw files.
