# LatinBERT: does controlling content improve author transfer?

**The topic-controlled recipe gives a small mean improvement in all three excluded-author folds on the primary single-couplet sample. Scores remain close to chance, and the advantage over control does not persist at six lines. This is limited exploratory evidence, not a reliable attribution method.**

Across the three authors, mean single-couplet AUC is **0.530** for untouched LatinBERT, **0.529** for the control sampler, and **0.543** for the topic-controlled sampler. The paired macro change is **+0.014**; 7 of 9 author/seed comparisons favor the topic recipe.

On the separate matched-length sample, six-line AUC is **0.594** for topic-controlled and **0.595** for control: essentially tied. Aggregating more text helps both recipes more than changing the sampler helps the primary single-couplet score.

All 18 runs completed the fixed 900 updates. No excluded-author result selected a checkpoint. Each recipe uses one encoder and cosine similarity; the reported means summarize repeated experiments and are not an inference ensemble. No Book III attribution was attempted.

![Held-out-author results](author_transfer.png)

## Primary results

AUC measures whether passages from different poems by the excluded author rank above different-author passages of the same meter and similar length. Chance is 0.5. AUC is not a probability that a historical author wrote a poem.

| Excluded author | Untouched base | Control, mean of 3 seeds | Topic-controlled, mean of 3 seeds | Topic minus control |
|---|---:|---:|---:|---:|
| Propertius | 0.530 | 0.507 | 0.533 | +0.026 |
| Tibullus | 0.541 | 0.554 | 0.559 | +0.005 |
| Ovid | 0.519 | 0.525 | 0.536 | +0.011 |
| Equal-author macro | 0.530 | 0.529 | 0.543 | +0.014 |

The reference poems come only from the known-author test partition. Ovid's evaluation is restricted to *Amores* to keep the main test in love elegy. All securely eligible Ovidian works in the training partition remain available to training when Ovid is not the excluded author. Each fold excludes its named author from training and development; Propertius is allowed in training for the Ovid and Tibullus folds. This is not a final untouched Propertius test.

| Excluded author | Eligible anchor poems in primary sample | Primary blocks, including references | Anchor poems in matched-length sample |
|---|---:|---:|---:|
| Propertius | 92 | 395 | 92 |
| Tibullus | 16 | 140 | 16 |
| Ovid | 49 | 258 | 48 |

Within each query, candidate poems receive equal total weight within the same-author and different-author labels. Query scores are averaged within anchor poem, then equally across anchor poems. Different-author reference counts are unequal across the two reference authors; the full results therefore also report each reference author separately. The macro score weights the three excluded authors equally.

## Does more text help?

![Matched passage-length results](passage_length.png)

Every input remains two lines. For four- and six-line comparisons, normalize the mean of two or three couplet embeddings from the same contiguous passage. This uses one model and one cosine-similarity rule. The same starts, poem set, and sample counts are used across lengths; four and two lines are prefixes of the six-line blocks. Reference length matching allows at most two words per couplet. Six-line blocks do not overlap.

On this matched set, the six-line minus two-line AUC change, averaged equally over authors and seeds, is **+0.062** for control and **+0.049** for topic-controlled training. At six lines, the macro AUC is 0.569 for the base, 0.595 for control, and 0.594 for topic-controlled training. These are conditional comparisons among poems with six consecutive eligible lines. They do not establish accuracy for poems that survive in only two or four lines, or a universally optimal passage length.

| Excluded author | Lines | Base | Control | Topic-controlled |
|---|---:|---:|---:|---:|
| Propertius | 2 | 0.569 | 0.532 | 0.534 |
| Propertius | 4 | 0.565 | 0.547 | 0.529 |
| Propertius | 6 | 0.585 | 0.580 | 0.564 |
| Tibullus | 2 | 0.563 | 0.535 | 0.557 |
| Tibullus | 4 | 0.578 | 0.581 | 0.591 |
| Tibullus | 6 | 0.590 | 0.644 | 0.645 |
| Ovid | 2 | 0.491 | 0.531 | 0.546 |
| Ovid | 4 | 0.532 | 0.558 | 0.569 |
| Ovid | 6 | 0.533 | 0.561 | 0.574 |

## What was held constant

Both recipes start from untouched `latincy/latin-bert`. Each has 393,216 trainable LoRA parameters: rank 16, alpha 32, query/value projections in layers 4–11, dropout 0.15. Base weights are frozen in float16 on MPS; adapters and AdamW state use float32. There is no integer quantization. Both use learning rate 0.0001, weight decay 0.05, 100 warmup updates, and the preceding intermediate experiment's cosine schedule with horizon 2,400. This is an equal-budget comparison, not a comparison of each recipe after separate optimization of its training duration. Training ends at update 900 for every run; development is recorded at 0, 300, 600, 900 for diagnosis only.

Each update has two microbatches of 24 couplets, one elegiac and one hexameter. Each contains two authors and four distinct poems per author, with three couplets per poem. Authors are balanced within meter. Both recipes use the same supervised contrastive loss (temperature 0.1), exclude same-poem comparisons, mask 25% of non-function words, and preferentially match couplet lengths within two words. A shortage of length-matched passages triggers the same documented fallback. Paired seeds have identical initial adapter weights; sample texts differ, so exact dropout random-number consumption is not guaranteed to remain identical.

The 18 completed runs used 49.4 summed training minutes, including their diagnostic development evaluations. Maximum observed MPS driver memory per run was 1.27 GB, not total system memory. Each run presented 43,200 couplets; author and poem repetition remain limitations of this small corpus.

## What changed in the sampler

The control samples poems and couplets randomly under the author, meter, and length constraints. The topic-controlled sampler alternates which author supplies four seed poems. It favors content-dissimilar seed poems and couplets, preferring distinct works when available, and matches a distinct poem and three similar couplets from the other author to each seed. This creates hard different-author comparisons within each matched slot. The loss still includes all eligible cross-author comparisons, not only the matched ones.

Content similarity is a **proxy**, derived from the untouched LatinBERT model by pooling non-function-word states. Vectors are centered using only each fold's training passages and normalized. No held-out-author texts fit the centering or enter the sampler. The content encoder is used only to choose training examples; inference still requires just the one adapted encoder. Contextual states can still encode style, diction, genre, and meter; we cannot claim to have isolated topic perfectly. This experiment tests a practical sampling intervention, not a proven separation of content and authorship.

A preflight audit found that the first sampler increased both same-author and different-author similarity. It was revised before any topic training or outer-author scoring; one preliminary control run was interrupted and excluded. All 18 reported runs started after the revision. The original plan, amendment, and both preflight audits are retained. The amended sampler is the only topic recipe evaluated on outer authors.

## Did the sampler implement the intended change?

Values below are averages of training-batch audits across seeds. Cosines use the frozen, training-centered content proxy. “Matched negatives” compares the two authors in corresponding sampling slots. “All negatives” includes the other slots too. Cross-work fraction measures same-author positive comparisons from different named works. Word difference averages the absolute couplet word-count difference over all negatives.

| Excluded author | Sampler | Positive content cosine | Matched negative cosine | All negative cosine | Positive cross-work fraction | Negative word difference |
|---|---|---:|---:|---:|---:|---:|
| Propertius | control | 0.060 | 0.046 | 0.046 | 0.225 | 1.018 |
| Propertius | topic_controlled | 0.023 | 0.105 | 0.040 | 0.500 | 0.969 |
| Tibullus | control | 0.049 | 0.042 | 0.043 | 0.218 | 1.120 |
| Tibullus | topic_controlled | 0.013 | 0.102 | 0.037 | 0.500 | 0.997 |
| Ovid | control | 0.066 | 0.057 | 0.057 | 0.000 | 1.065 |
| Ovid | topic_controlled | 0.052 | 0.119 | 0.064 | 0.000 | 1.184 |

Poem/topic diversity and lexical selection can change which passages are repeated. Those changes are part of the sampling intervention; this does not identify which individual sampling component caused any outcome. Every run records per-passage exposure counts and length fallback counts.

## Learning on familiar authors

These diagnostic probes use up to four couplets per eligible love-elegy poem, fixed before training. They exclude the outer held-out author. Scores average queries within poems and then authors equally; they did not select a checkpoint. A topic recipe that preserves the base score while learning little on the training probe may be underfitting at this fixed budget. Beating a damaged control alone would not demonstrate newly learned transferable style.

| Excluded author | Recipe | Base train probe | Final train probe | Base development | Final development |
|---|---|---:|---:|---:|---:|
| Propertius | control | 0.525 | 0.797 | 0.558 | 0.707 |
| Propertius | topic_controlled | 0.525 | 0.720 | 0.558 | 0.728 |
| Tibullus | control | 0.520 | 0.645 | 0.508 | 0.605 |
| Tibullus | topic_controlled | 0.520 | 0.617 | 0.508 | 0.586 |
| Ovid | control | 0.529 | 0.564 | 0.491 | 0.599 |
| Ovid | topic_controlled | 0.529 | 0.532 | 0.491 | 0.523 |

## Seed-level results

| Excluded author | Seed | Control | Topic-controlled | Paired change |
|---|---:|---:|---:|---:|
| Propertius | 20261120 | 0.491 | 0.540 | +0.049 |
| Propertius | 20261121 | 0.509 | 0.538 | +0.029 |
| Propertius | 20261122 | 0.523 | 0.523 | +0.000 |
| Tibullus | 20261120 | 0.558 | 0.548 | -0.010 |
| Tibullus | 20261121 | 0.542 | 0.549 | +0.007 |
| Tibullus | 20261122 | 0.560 | 0.579 | +0.019 |
| Ovid | 20261120 | 0.535 | 0.518 | -0.018 |
| Ovid | 20261121 | 0.526 | 0.546 | +0.019 |
| Ovid | 20261122 | 0.513 | 0.546 | +0.033 |

Three seeds measure some optimization variation, not historical uncertainty. The three folds reuse texts in different roles and share reference poems; they are not three independent populations. No confidence interval treating couplets as independent observations is claimed. The fixed primary sample differs from the preceding single-Propertius experiment; compare the three recipes within this report rather than interpreting changes from earlier headline AUCs.

## What this can support

The topic-controlled recipe gives a small mean improvement in all three excluded-author folds on the primary single-couplet sample. Scores remain close to chance, and the advantage over control does not persist at six lines. This is limited exploratory evidence, not a reliable attribution method. Even a consistent gain would need further checks before disputed-poem attribution: there are only three substantial elegiac authors in this study, only two elegiac training authors per fold, and many stylistic distinctions can track individual works. The score tests an unfamiliar author's coherence against familiar-author references. It does not fully validate separating several unfamiliar authors from one another, nor calibrate a rejection threshold or probability of Sulpicia's authorship. Propertius had already been inspected in earlier experiments. Exclusion is from supervised fine-tuning; original LatinBERT pretraining may have included these authors.

## Recommended next step

Keep the two-line encoder and use equal-length, poem-level aggregation when more text survives. Before another tuning round, enlarge and stabilize the reference-passage sample within the existing test poem partitions, and repeat passage sampling under a fixed protocol. The untouched Propertius baseline is 0.530 on the primary two-line sample and 0.569 on the separate matched-length two-line sample; this difference shows that passage and reference selection matters. Those two samples were defined before evaluation and were not chosen for favorable scores. The current positive sampler result is too small and length-dependent to justify adopting it as a definitive improvement or assigning the disputed poems to authors.

## Verification and files

Frozen base weights remained unchanged in every run. Train, development, and outer-test poem groups are disjoint within each fold. Paired initializations match. Independent embedding code reproduces exported vectors, and reloading each adapter reproduces its development score. The single-couplet metric was checked against the preceding implementation using synthetic vectors and training texts. All outer evaluations followed the global checkpoint lock.

- [Experiment plan](experiment_plan.json), [sampling amendment](sampling_amendment.json), [global checkpoint lock](selection_locked.json)
- [Full results](test_results.json), [fixed test samples](test_design.json), [verification](verification.json), [metric checks](metric_checks.json)
- [Final sampler preflight](sampler_preflight.json), [superseded preflight](sampler_preflight_v1.json)
- [Preparation code](prepare.py), [training code](train.py), [evaluation code](evaluate.py), [model helpers](model_utils.py), [inference code](embed.py)

Run adapters, diagnostic trajectories, exposure counts, and embeddings are in `runs/`. For inference, pass the chosen run's `adapter/` directory explicitly with `embed.py --adapter ...`; no final universal adapter was selected. The bundle excludes the base model and corpus and depends on their existing local copies. The content cache can be rebuilt with `python outputs/latinbert-topic-transfer/prepare.py --cache-only` from the workspace root; hashes and fold definitions are recorded.

The methodological motivation comes from work on [transfer of authorship representations](https://aclanthology.org/2021.emnlp-main.70/), [topic leakage in authorship evaluation](https://aclanthology.org/2024.tacl-1.75/), and [content-aware contrastive learning](https://arxiv.org/abs/2411.18472). Our sampler is a Latin-specific experiment inspired by these ideas, not a replication of their published systems.
