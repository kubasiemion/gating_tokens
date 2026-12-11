If I get one litmus-paper experiment, I want a reversible within-response regime switch.
Not across prompts.
 Not across runs.
 Not across models first.
Within one sampled response.
The experiment
Keep the topic fixed, the model fixed, the temperature fixed, and the response length fixed.
 Only change the mode of continuation section by section.
For example:
Write three sections of roughly equal length.

Section I — Formal derivation:
Derive carefully why the present value of a perpetuity is C/r.

Section II — Informal explanation:
Explain the same result to an intelligent non-expert without doing algebra.

Section III — Formal derivation again:
Return to formal derivation and justify the result from the geometric-series view.Then run the mirror version:
Section I — Informal explanation
Section II — Formal derivation
Section III — Informal explanationAnd, if you want the killer variant, a third template:
Section I — Formal correct derivation
Section II — Formal but wrong/coherent derivation under a misleading framing
Section III — Formal correct derivation againSame domain, same local vocabulary, same run.
 Only the constraint regime changes.

---
On your two points:
1. Boundary mismatch is ambiguous unless we design for it.
 A section boundary not lining up with a regime switch can mean at least four different things:

the classifier is wrong,
the model did not actually switch regime,
the switch happened with lag,
the switch happened early because the model planned ahead.
So the section labels cannot be treated as ground truth for the instant of switching. They are only ground truth for the intended local task.
That suggests a better evaluation logic:
use the prompt-defined section markers as the exogenous reference,
but score the dynamics in a transition band around each marker, not at a single token,

and separate raw observables from classifier output.
Concretely, I would track three things independently:

H
tail mass
classifier state
Then the interpretations become cleaner:
• raw H/tail mass shift, classifier does not
 → classifier failure or oversimplification
• classifier shift, raw observables do not
 → likely classifier artifact
• all signals shift, but with consistent lag
 → real regime switch, non-instantaneous
• all signals shift before the boundary
 → anticipatory planning
• nothing shifts anywhere despite clean sectioning
 → either the model ignored the instruction, or the local task-type difference is not strong enough to induce a regime change
That is much better than “did the classifier flip exactly at the marker?”
A very good statistic here would be a boundary-triggered average: align many runs on the section markers and average the signal trajectories around them. If there is a real effect, it should show up as a smooth, repeatable local deformation around the boundaries even if single runs are noisy.
2. Length control absolutely needs tightening.
 You are right: “roughly equal length” is too loose. Section III compression would contaminate the result immediately.
I would not trust the model to obey exact token counts. Better to make the analysis robust to imperfect obedience.
So I would do both:
in the prompt, impose explicit section budgets in words, not tokens, with hard markers;

in the analysis, ignore the tails of sections and compare only fixed core windows.
For example:
Write exactly three sections, marked [S1], [S2], [S3].

Each section must be 90–110 words.
Do not shorten the last section.
Do not add introduction or conclusion.Then in analysis:

define a transition zone of, say, 20 tokens after each marker,
define a core zone as tokens 25–85 after the marker,
estimate period / H / tail mass only on the core zones.
That way:

opening marker noise is excluded,
wrap-up compression is excluded,
and section-length drift matters less.
In fact, for the litmus version, I would make the sections longer than feels natural, precisely to prevent compression from dominating.
So the refined experiment becomes:

one topic
alternating section modes
hard section markers
explicit length budgets
boundary-triggered averaging
raw observables and classifier evaluated separately
core-window analysis, not full-section averaging
And the key question is no longer:
 “does the classifier switch exactly at the boundary?”
It is:
 “does the local signal field reorganize systematically around intended regime changes, in a way that survives boundary lag, anticipation, and section-length drift?”
That is a much better experiment.