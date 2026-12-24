## Findings

**Headline: the CNN edges out the feature baseline overall, and the two models make different mistakes.**

| Metric (test, 34,585 wafers) | LightGBM baseline | CNN | Change |
|---|---|---|---|
| Macro-F1 | 0.861 | **0.868** | +0.007 |
| Yield-loss capture | 0.921 | 0.921 | ≈ 0 |
| Accuracy | 0.967 | 0.973 | +0.006 |

| By class | LightGBM precision / recall | CNN precision / recall | LightGBM F1 | CNN F1 |
|---|---|---|---|---|
| Scratch | 0.68 / 0.70 | 0.65 / 0.83 | 0.689 | **0.733** |
| Edge-Loc | 0.73 / 0.87 | 0.81 / 0.85 | 0.794 | **0.832** |
| Loc | 0.67 / 0.76 | 0.79 / 0.68 | 0.713 | **0.731** |
| Random | 0.93 / 0.87 | 0.92 / 0.90 | 0.898 | **0.906** |
| Edge-Ring | 0.98 / 0.98 | 0.99 / 0.98 | 0.978 | **0.984** |
| Center | 0.90 / 0.90 | 0.84 / 0.93 | **0.900** | 0.885 |
| Near-full (30 wafers) | 0.91 / 1.00 | 0.91 / 0.97 | **0.952** | 0.935 |
| Donut | 0.86 / 0.82 | 0.77 / 0.86 | **0.839** | 0.817 |

**Why F1 and not recall alone:** the two models weight rare classes differently (full inverse frequency for LightGBM, its square root for the CNN), so they trade precision for recall at different points. On recall alone, `Loc` and `Edge-Loc` would look worse with the CNN and `Center` and `Donut` better; on F1 all four are the other way round.

**What the CNN improved:** `Scratch` F1 rose from 0.69 to 0.73, with recall up from 0.70 to 0.83. A scratch is a thin line, which ring averages and cluster statistics describe poorly but convolutions pick up directly. This was the baseline's biggest weakness.

**What got worse:** the CNN calls 9% of `Loc` wafers `Center` (LightGBM: 3%), which goes with the drop in `Center` precision from 0.90 to 0.84. A cluster's *position* separates these two classes, and the handcrafted "distance of the largest cluster from the centre" feature encodes position more explicitly than a CNN with global average pooling. That is a plausible explanation, not a tested one. `Loc` itself is not worse overall: its recall fell (0.76 to 0.68), but its precision rose more (0.67 to 0.79).

**How confident is the +0.007?** Not very. This is a single training run with one random seed, and validation macro-F1 still moved between 0.76 and 0.85 from epoch to epoch. The honest reading is that **the two models are roughly on par overall but make different mistakes**: the CNN is ahead on `Scratch` and `Edge-Loc`, the features on `Center` and `Donut`. The per-class gaps come from the same single run, so they are uncertain too. That makes an ensemble the natural next step.

**Grad-CAM sanity check:** the model looks at the right dies. Heat sits on the wafer edge for `Edge-Ring`, on the line for `Scratch`, on the local blob for `Loc`, and on the ring for `Donut`. This matters for a fab: a model that scored well by keying on artefacts (map size, die count) would not transfer to new products.

**Training:** 15 epochs, 16 minutes on a free Colab T4. Validation macro-F1 was still noisy and rising at the end, so more epochs, a lower learning rate or averaging several seeds would likely help.

**Next steps for this model**
1. Average the CNN's and LightGBM's predicted probabilities (cheap, uses existing models).
2. Add the wafer's polar coordinates as extra input channels, so the CNN can use position the way the features do.
3. Report the mean and spread over 3–5 seeds instead of a single run.
