# Author classification with frozen LatinBERT

**The classifier recognizes known authors with 81.4% balanced accuracy on new couplets, but its excluded-author predictions are not uniform. Their average largest softmax probability is 77.0%. Entropy distinguishes excluded from known elegies only weakly: AUC 0.562.**

Nine runs are complete: Propertius, Tibullus, and Ovid each excluded in turn, with three training seeds per fold. Each run uses four known-author output classes. No excluded-author poem trains the classifier, chooses its checkpoint, or sets its rejection threshold. No Book III attribution was attempted.

![Recognition and rejection performance](performance.png)

## Assessment of the idea

Changing the output to author classification is a sensible experiment with this small corpus. It directly tests whether the frozen embeddings contain usable distinctions among the authors we can supervise. But a classifier trained only on known names must allocate all of its probability among those names; it has no explicit “none of these” class. An unfamiliar author may resemble one known author more than another. Uniformity is therefore not a necessary result of unfamiliarity.

Uniformity alone is also insufficient: a model that always outputs 25% for each of four authors would look perfectly uncertain on excluded poems while failing to recognize known authors. And a mean prediction near uniform can hide individual passages classified confidently into different classes. We therefore measure known-author accuracy, per-passage uncertainty, and whether uncertainty separates known and excluded authors. The entropy of an averaged prediction is recorded separately from average per-passage entropy.

There is an additional literary complication: an unfamiliar elegist need not look equally like Horace, Virgil, and the known elegists. The primary novelty test compares excluded love elegies with known love elegies, and a secondary diagnostic renormalizes probabilities over just the two known elegists. Classification can test unfamiliarity; even a perfect rejection rule would not establish that several rejected poems share the same unknown author.

Maximum-softmax confidence is a standard initial baseline for unfamiliar-input detection ([Hendrycks and Gimpel](https://arxiv.org/abs/1610.02136)). Neural-network softmax probabilities can be poorly calibrated ([Guo et al.](https://arxiv.org/abs/1706.04599)). Here the prespecified novelty score is normalized entropy, using the full distribution. There is no temperature adjustment or objective that forces excluded poems toward uniformity, and these softmax values are not calibrated probabilities of historical authorship.

## Main results: one couplet at a time

The accuracy column measures four-way classification of new poems by known authors; balanced chance accuracy is 25%. Novelty AUC measures whether an excluded-author passage has higher entropy than a known-author elegy; chance is 0.5. The word-matched version restricts comparisons to the same meter and a difference of at most two words. These are different tasks from the earlier same-author similarity AUC and cannot be compared numerically as if they were the same test.

| Excluded author | Known-author accuracy | Novelty AUC | Word-matched novelty AUC | Excluded passage's largest probability |
|---|---:|---:|---:|---:|
| Propertius | 79.8% | 0.562 | 0.572 | 78.3% |
| Tibullus | 80.4% | 0.562 | 0.562 | 77.0% |
| Ovid | 83.9% | 0.561 | 0.569 | 75.6% |
| Equal-fold mean | 81.4% | 0.562 | 0.568 | 77.0% |

The classifier has learned useful known-author distinctions. Its unfamiliar-author detection is much weaker. The averaged largest probability is measured on each individual passage before averaging across poems and seeds; it is not the largest element of an averaged distribution.

![Excluded-author probability distributions](unknown_predictions.png)

For example, excluded Tibullus has average probability about 46% Ovid and 50% Propertius. Nevertheless, the average largest probability on an individual Tibullus passage is about 77%. A nearly balanced aggregate over the two elegists does not mean the classifier expresses that balance on each passage.

## Does uncertainty identify the unfamiliar poems?

Normalized entropy is 0 for certainty and 1 for an exactly uniform distribution. “Near uniform” here means entropy at least 0.95, a descriptive threshold set before testing. The rejection threshold is a different quantity: each run uses the 90th weighted percentile of entropy among known-author validation love elegies, then rejects test passages strictly above it. The threshold never sees the excluded author.

| Excluded author | Known-elegy entropy | Excluded-elegy entropy | Excluded near-uniform fraction | Known false rejection | Excluded rejection |
|---|---:|---:|---:|---:|---:|
| Propertius | 0.319 | 0.365 | 0.51% | 19.0% | 24.5% |
| Tibullus | 0.332 | 0.370 | 0.00% | 16.2% | 22.7% |
| Ovid | 0.358 | 0.395 | 0.00% | 10.4% | 8.8% |

On average the threshold rejects 18.7% of excluded passages while also rejecting 15.2% of known-author test elegies. That separation is too weak for reliable “none of the above” decisions. The nominal 10% validation rejection does not guarantee a 10% test false-rejection rate, especially with small validation sets reused for checkpoint selection.

![Uncertainty with and without the non-elegist output classes](uncertainty.png)

| Excluded author | Known elegist outputs retained | Known conditional entropy | Excluded conditional entropy |
|---|---|---:|---:|
| Propertius | Ovid, Tibullus | 0.506 | 0.574 |
| Tibullus | Ovid, Propertius | 0.573 | 0.639 |
| Ovid | Propertius, Tibullus | 0.559 | 0.651 |

Restricting the outputs to the known elegists removes the simplistic demand that elegy be equally likely to be Virgil or Horace. Even then, individual excluded passages are not generally uniform. This is a diagnostic view of the same classifier, not a separately trained model or an extra score combined into a decision rule.

## Averaging within poems

A secondary analysis averages the probabilities from up to eight sampled couplets within each poem. Known-author balanced accuracy rises to **97.0%**, and entropy-based novelty AUC rises to **0.682**. The per-fold poem-level novelty scores are 0.744 for Propertius, 0.595 for Tibullus, and 0.707 for Ovid.

This is encouraging for longer texts, but it is not 97% accuracy on unknown authors. The classification result assumes the true author is one of the four known names. Poem aggregation uses different amounts of text for short poems and is not length-matched; the main controlled analysis remains at the couplet level. No couplet-level rejection threshold is reused as a supposedly calibrated poem-level threshold. Averaging can reveal inconsistency across passages; it can also reflect changing topics or sampling. This does not validate clustering rejected poems into unknown authors.

## Architecture and training

```text
Two normalized Latin lines
    → completely frozen original LatinBERT
    → normalized, equal-word mean of last-layer token states (768 numbers)
    → LayerNorm without learned parameters
    → dense layer with 128 units → GELU → 30% dropout
    → dense layer with 4 outputs → softmax author probabilities
```

Only **98,948 parameters** are trained. The model uses ordinary cross-entropy loss. Each batch includes four authors, four distinct poems per author, and four sampled couplets per poem. Thus author and poem sampling are balanced; short poems use within-poem replacement only when necessary. The original frozen-feature cache is reused, and LatinBERT is not loaded during CPU head training.

AdamW uses learning rate 0.001, 100 warmup updates, weight decay 0.05, and a maximum of 3,000 updates. Every 50 updates, evaluate negative log likelihood on known-author validation poems, weighting authors equally, poems equally within author, and sampled couplets equally within poem. Save only an improvement greater than 0.002; stop after eight checks without improvement. The initial random classifier is an eligible checkpoint. There is no label smoothing, unknown-author training data, entropy-maximizing objective, or temperature scaling. The nine recorded training loops plus their selection checks took 5.5 summed seconds, excluding feature extraction, startup, and outer evaluation.

The experiment plan and test samples were saved before training. All nine checkpoint hashes were locked before current-run outer-author evaluation. The same validation data select checkpoints and set rejection thresholds; this is not independent calibration. Test authors have also been inspected in earlier experiments, so the findings remain exploratory.

| Excluded author | Seed | Selected/completed updates | Train-probe accuracy | Validation accuracy | Known test accuracy | Novelty AUC |
|---|---:|---:|---:|---:|---:|---:|
| Propertius | 20261120 | 350/750 | 89.4% | 84.6% | 79.7% | 0.602 |
| Propertius | 20261121 | 650/1050 | 93.0% | 81.6% | 79.3% | 0.526 |
| Propertius | 20261122 | 700/1100 | 94.3% | 84.1% | 80.4% | 0.558 |
| Tibullus | 20261120 | 800/1200 | 90.8% | 81.3% | 79.2% | 0.552 |
| Tibullus | 20261121 | 1150/1550 | 93.5% | 81.0% | 82.3% | 0.581 |
| Tibullus | 20261122 | 500/900 | 88.4% | 78.2% | 79.8% | 0.553 |
| Ovid | 20261120 | 250/650 | 87.3% | 81.6% | 84.8% | 0.563 |
| Ovid | 20261121 | 200/600 | 88.1% | 81.9% | 80.2% | 0.567 |
| Ovid | 20261122 | 400/800 | 90.7% | 79.4% | 86.6% | 0.553 |

## Per-author accuracy and sample sizes

The classifier sees all four known labels at inference. Below, each author's couplets are weighted equally by poem. Accuracy is not solely due to separating elegy from hexameter, though genre can still contribute strongly.

| Excluded author | Known test author | Couplets correctly classified |
|---|---|---:|
| Propertius | Horace | 87.5% |
| Propertius | Ovid | 70.2% |
| Propertius | Tibullus | 75.0% |
| Propertius | Virgil | 86.5% |
| Tibullus | Horace | 91.0% |
| Tibullus | Ovid | 67.9% |
| Tibullus | Propertius | 73.2% |
| Tibullus | Virgil | 89.6% |
| Ovid | Horace | 86.1% |
| Ovid | Propertius | 78.6% |
| Ovid | Tibullus | 81.2% |
| Ovid | Virgil | 89.6% |

| Excluded author | Known test poems, all genres | Known reference love elegies | Excluded love elegies |
|---|---:|---:|---:|
| Propertius | 25 | 7 | 92 |
| Tibullus | 37 | 19 | 16 |
| Ovid | 26 | 16 | 49 |

The fixed samples contain at most eight randomly selected couplets per poem. Training, validation, known test, and excluded test poem groups are disjoint within each fold. Ovid's primary excluded test is restricted to *Amores*, while eligible known-author classification and training use the corpus's other retained works. Existing disputed-text exclusions and quarantines remain unchanged. Propertius may train the Ovid and Tibullus classifiers, while remaining absent from his own fold. Base-model pretraining may have contained these authors; exclusion refers to our supervised training only.

Known-author averages weight each author and poem equally; excluded-author averages weight each poem equally. Novelty AUC compares known and excluded distributions with equal label mass, with author/poem weights within each. Word-matched ranking uses only available known references within two words and equal available-author/poem weights per excluded query. The three seeds summarize optimization variation; the overlapping author folds are not independent historical samples. No couplet-level independence assumption or statistical-significance claim is made.

## What this supports

The user's proposed change succeeds at building an effective closed-set author classifier on these test poems. It does not make unfamiliar authors produce uniform predictions automatically. Freezing LatinBERT and changing the objective are enough for useful recognition, but reliable rejection requires its own evidence.

This is a useful platform for a next experiment with an explicit unfamiliar-author rejection mechanism, tuned using whole authors withheld within development rather than using the final excluded author. With so few elegists, that development task is itself difficult and should remain separate from any claimed historical attribution. We should not yet interpret the four probabilities as authorship probabilities for Book III, or infer that two rejected poems share an author.

## Files and verification

- [Experiment plan](experiment_plan.json), [fixed samples](design.json), [checkpoint lock](selection_locked.json)
- [Full results](test_results.json), [preflight checks](preflight_checks.json), [verification](verification.json), [public inference check](inference_check.json)
- [Training/evaluation code](run.py), [classifier layers](classifier.py), [inference command](infer.py)

Each run directory contains the saved classifier, class names and threshold, training history, sample exposure counts, test probabilities, and a JSON table of each excluded poem's probability distribution. No universal classifier was selected using test performance; each run excludes its named author. A deployment model trained on all authors has not been fitted.

Preflight checks cover entropy at uniform and one-hot predictions, the distinction between mean entropy and entropy of a mean, perfect synthetic classification and novelty cases, author/poem-balanced batches, poem-group separation, finite gradients, unchanged inputs, and normalized probabilities. Reloaded models reproduce recorded predictions and selected validation loss. The public inference command re-encodes the test corpus with frozen LatinBERT and checks against exported probabilities with identical batching. Float16 padding changes can cause small numerical differences under different batch composition.

Use `infer.py --input pairs.jsonl --output predictions.json --run runs/RUN_NAME` with normalized two-line `model_text` fields. It returns the four probabilities and entropy, not an assertion that an unknown author is one of those four. For reproduction, the stages are `run.py prepare`, `run.py train`, `run.py cache_test`, and `run.py evaluate` in a fresh output copy. Dependencies are the existing corpus, base model at `work/model`, and the frozen-feature cache from the preceding head experiment. The bundle excludes those large shared inputs and includes all nine classifiers, predictions, code, plans, reports, and charts.
