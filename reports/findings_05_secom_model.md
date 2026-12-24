## Findings

**Headline: on a realistic time-ordered test, process sensors barely predict failures, and the reason is drift, not the model.**

| | Logistic (L1) | LightGBM |
|---|---|---|
| Random-CV PR-AUC (fail rate 0.066) | 0.192 ± 0.040 | 0.196 ± 0.052 |
| **Time-split PR-AUC** (fail rate 0.055) | 0.082 [0.044, 0.172] | 0.086 [0.054, 0.143] |
| Time-split ROC-AUC | 0.539 [0.420, 0.664] | 0.662 [0.570, 0.749] |
| Recall at 5% false alarms | 0.15 (4 of 26) | 0.04 (1 of 26) |

*Brackets: bootstrap 95% intervals. Test period: 471 runs, 26 failures.*

**1. Random cross-validation overstates performance about 2x.** Shuffled CV gives PR-AUC ~0.19, about 3x the fail rate. On the later, unseen time period it drops to ~0.08, only 1.5x the fail rate, and the confidence interval reaches down to random. Many published SECOM results use shuffled CV; this is why they look better than a model would perform in a fab.

Much of the shuffled score is the calendar: failures cluster in the early weeks, and shuffled folds let a model recognise *when* a run happened. The same LightGBM given **only the timestamp** scores 0.180 ± 0.077, close to the 0.196 ± 0.052 it gets from all sensors.

**2. The sensor readings themselves shift over time.** A classifier can tell training-period runs from test-period runs with **AUC 0.996** (adversarial validation). A handful of sensors (f116, f542, f058) account for most of the difference. This is not one event around the split: the same check scores 0.996–0.999 at every cut point from 30% to 80% of the runs, so the readings keep drifting through the whole period, with different sensors leading (`f542` at the cuts up to 20 September, `f116` at the later ones).

**3. The sensor–failure relationship changes too.** `f059` is by far the most important sensor in training (top SHAP value, and the largest L1 coefficient), and on its own separates failures with AUC 0.76. In the test period it carries no signal (0.47). Of the 10 most important sensors, 7 lose most of their signal after the split, and `f000` *reverses*: failing runs read low on it in training (AUC 0.38) and high afterwards (0.60). Only `f033` (0.62 → 0.58) and `f102` (0.42 → 0.40) keep both their direction and most of their strength. This is *concept drift*: the model learned real patterns, but they stopped holding.

None of this is conclusive for a single sensor: with 26 test failures, the test-period 95% interval of all ten includes 0.5 (no signal).

**4. The two models agree on what mattered.** L1 logistic regression keeps 63 of 274 sensors; 7 of its top 20 overlap with LightGBM's top 20 SHAP sensors, and both rank `f059` first. So the signal in the training period is not an artefact of one model. Part of it is the time trend, though: comparing only runs of the same week, the AUC of `f059` is 0.66 instead of 0.76.

**What this means for a fab**
- A static model trained once is **not** ready to run as a fail alarm: at a 5% false-alarm budget it catches at most 4 of 26 failures.
- It *is* useful as a **sensor shortlist** for engineers: `f033` and `f102` point the same way before and after the shift (the best leads, still to be confirmed on more failures), `f059` was the strongest signal until late September, and `f116`, `f542`, `f058` are the sensors that changed most. All three lists are worth a process-engineering review. `f000` is a warning rather than a lead: a rule built on it in training would have pointed the wrong way afterwards.
- A next model should favour sensors whose signal is **stable over time**, not just strong in the training window.
- Deployment would need **regular retraining** on recent runs and **monitoring of the model's hit rate** on newly labeled ones. The adversarial check alone would not do: with drift this constant it would probably raise an alarm every week.

**Limitations:** only ~3 months of data and 104 failures in total, so every test number has a wide interval. Sensor names are anonymised, so domain interpretation stops at "which sensor", not "which tool".
