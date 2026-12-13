# Frozen LatinBERT with an authorship network

**The frozen-encoder head scores 0.520 versus 0.530 for the original embeddings on the primary single-couplet test. It improves the mean in 1 of three excluded-author folds (5 of nine seed comparisons).**

This round does not improve overall single-couplet transfer over untouched LatinBERT. The architecture preserves LatinBERT completely and learns only a small network after its embeddings. All nine runs are complete. The scores measure author similarity, not the probability that a particular historical author wrote a poem. No disputed Book III poem was used or attributed.

![Author transfer results](author_transfer.png)

## Primary results

AUC measures whether a passage is more similar to another poem by the same excluded author than to a different author's poem of the same meter and similar length. Chance is 0.5. Head values average three separately trained seeds; inference uses a single chosen head, not an ensemble.

| Excluded author | Original embeddings | Frozen encoder + head | Change | Earlier LoRA control | Earlier LoRA topic |
|---|---:|---:|---:|---:|---:|
| Propertius | 0.530 | 0.523 | -0.007 | 0.507 | 0.533 |
| Tibullus | 0.541 | 0.549 | +0.008 | 0.554 | 0.559 |
| Ovid | 0.519 | 0.490 | -0.030 | 0.525 | 0.536 |
| Equal-author mean | 0.530 | 0.520 | -0.010 | 0.529 | 0.543 |

The original embeddings and head use exactly the same fixed test passages, poem partitions, reference passages, and scoring code. The earlier LoRA figures use these same test samples too, but are contextual comparisons: this round also changes masking, the optimizer schedule, and checkpoint selection. It is not a controlled estimate of changing architecture alone.

## Architecture

```text
Two normalized Latin lines
    → original LatinBERT, completely frozen and in evaluation mode
    → equal-word mean of last-layer token states, then normalize (768 numbers)
    → small residual network: 768 → 256 → 768
    → normalize → cosine similarity between passages
```

The residual branch applies LayerNorm without learned parameters, a dense layer, GELU activation, 20% dropout, and a second dense layer. Its output is added to the original vector. The second layer starts at zero, so the initial model returns the original embeddings. Both dense layers then learn; there are **394,240 trainable parameters**. No LoRA module is attached, no LatinBERT layer is updated, and there is no integer quantization. Frozen encoding uses float16 on this Mac's MPS device; the head trains in float32 on CPU.

The aim is a reusable authorship similarity space. A classifier restricted to the known author names would not itself answer whether two poems belong to the same previously unseen author. Here, different poems by the same training author are positive pairs; different authors are negative pairs. Cosine similarity of the transformed embeddings remains the only inference score.

Freezing preserves the pretrained representation, but it does not guarantee authorship information survives mean pooling or that the added network will use style rather than content. The head can still overfit our small author set. This follows the fixed-feature-extractor approach described in [PyTorch's transfer-learning tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial).

## Training and checkpoint selection

Each update averages two supervised contrastive losses, one from elegiac couplets and one from hexameter pairs. Each microbatch contains two authors, four distinct poems per author, and three couplets per poem (24 inputs). All same-poem comparisons are excluded. Random sampling prefers lengths within two words of a common target, with fallback when too few candidates exist. Author pairs cycle within meter. The temperature is 0.1.

Cached embeddings are unmasked. Regularization comes from head dropout, AdamW weight decay 0.05, identity initialization, and early stopping. Learning rate rises to 0.0003 over 100 updates and stays constant. The maximum is 3,000 updates. Every 100 updates, evaluate a pre-existing fixed development sample of separate poems by the known authors. Save a checkpoint only when macro author-verification AUC improves by more than 0.002; stop after five checks without such an improvement. The unchanged initial model is an eligible checkpoint. Training-probe scores are diagnostics, not a selection criterion.

These rules and the architecture were recorded before training. All nine selected head hashes were locked before any current-run outer-author scoring. Development selection can itself overfit a small validation set; its scores are not independent accuracy estimates. The test authors were inspected in earlier experiments, so this remains exploratory rather than a fresh confirmation.

![Development curves](development.png)

| Excluded author | Seed | Selected / completed updates | Selected train-probe AUC | Selected development AUC | Outer-author AUC |
|---|---:|---:|---:|---:|---:|
| Propertius | 20261120 | 300 / 800 | 0.794 | 0.717 | 0.530 |
| Propertius | 20261121 | 600 / 1100 | 0.895 | 0.733 | 0.498 |
| Propertius | 20261122 | 500 / 1000 | 0.867 | 0.711 | 0.541 |
| Tibullus | 20261120 | 200 / 700 | 0.626 | 0.581 | 0.545 |
| Tibullus | 20261121 | 300 / 800 | 0.665 | 0.586 | 0.551 |
| Tibullus | 20261122 | 500 / 1000 | 0.727 | 0.595 | 0.550 |
| Ovid | 20261120 | 500 / 1000 | 0.904 | 0.910 | 0.472 |
| Ovid | 20261121 | 600 / 1100 | 0.939 | 0.801 | 0.519 |
| Ovid | 20261122 | 1100 / 1600 | 0.989 | 0.896 | 0.478 |

## More than one couplet

![Passage length](passage_length.png)

Every encoder input remains two lines. For longer comparisons, average two or three transformed couplet vectors and normalize. On a separate matched sample, two- and four-line inputs are prefixes of six-line blocks with identical starts and poem sets. Blocks never cross a poem, document, or gap. Reference length tolerance is two words per couplet.

| Excluded author | Lines | Original embeddings | Frozen encoder + head |
|---|---:|---:|---:|
| Propertius | 2 | 0.569 | 0.499 |
| Propertius | 4 | 0.565 | 0.546 |
| Propertius | 6 | 0.585 | 0.574 |
| Tibullus | 2 | 0.563 | 0.511 |
| Tibullus | 4 | 0.578 | 0.569 |
| Tibullus | 6 | 0.590 | 0.622 |
| Ovid | 2 | 0.491 | 0.512 |
| Ovid | 4 | 0.532 | 0.545 |
| Ovid | 6 | 0.533 | 0.543 |

Equal-author mean AUC on the matched sample is 0.507 at two lines, 0.553 at four, and 0.580 at six. The corresponding original-embedding scores are 0.541, 0.558, and 0.569. These differ from the primary two-line scores because the passage sample differs. The length experiment excludes poems without six consecutive eligible lines and cannot establish performance for the shortest surviving poems.

## Data boundaries and interpretation

Each fold excludes its named author from training and development. Propertius is included in the training pools for the Tibullus and Ovid folds. Within a fold, training, development, known-author test, and excluded-author test poem groups are disjoint. Original LatinBERT pretraining may have included these texts; “excluded” refers to our supervised adaptation only.

The unchanged corpus comprises eligible works of Tibullus, Propertius, Ovid, Horace, and Virgil. Ovid's outer-author elegy test uses *Amores*. The corpus's existing quarantines and disputed-text exclusions remain in force. Grattius and Book III are unused. There are only two elegiac training authors in each fold, so topic, individual work, and author remain difficult to separate.

Query candidates have the same meter and approximately equal word counts; candidate poems receive equal weight within the positive and negative labels. Scores average queries within anchor poem, then poems within author, and the reported overall mean weights authors equally. Different-author reference counts remain unequal. Per-reference-author diagnostics are in the full JSON. The three folds overlap in their underlying corpus; three seeds measure optimization variation, not historical uncertainty. No confidence intervals treating couplets as independent observations are claimed.

This experiment tests whether an excluded author's poems resemble one another against known-author references. It does not yet validate separating several unknown authors from one another, calibrate a rejection threshold, or identify Sulpicia. High known-author development scores alongside weak excluded-author scores would indicate a transfer problem, even if training itself is well regularized.

## What we learned

The main benefit is computational: frozen features make repeated head training very cheap. The primary author-transfer result is weaker than the original embeddings on average, with a small gain for Tibullus and declines for Propertius and Ovid. This single experiment does not show that all possible frozen-feature heads would fail.

The Ovid-excluded heads reached approximately 0.80–0.91 on known-author development poems but averaged 0.490 on Ovid. Their training scores were approximately 0.90–0.99. A very high training score alone does not establish overfitting; the gap between known-author success and excluded-author performance is the more relevant finding here. The head learns distinctions among familiar authors that do not reliably transfer to an unfamiliar author. Frozen base weights prevent changes to LatinBERT itself, but the added transformation can still discard useful distinctions or emphasize corpus-specific ones.

At six lines, the head's mean AUC of 0.580 is a little above the original embeddings' 0.569 on the matched sample, but below the previous LoRA recipes' approximately 0.594–0.595. Longer passages help, without establishing dependable authorship inference. The larger generalization issue is still unresolved; increasing training duration alone is not supported by these results.

I would retain this inexpensive frozen-feature setup as a testing platform, but would not adopt the current head for Book III attribution. A useful next controlled comparison would constrain how far the head can alter the original similarity structure, and compare it with a simple linear projection under the same development-only selection rule. That would test whether head flexibility, rather than changes inside LatinBERT, is part of the transfer problem. It would still need validation on unfamiliar authors before interpreting disputed poems.

## Resources and reproducibility

The 17,411 training/development-union embeddings took 40.6 seconds to cache, with 1.13 GB peak observed MPS driver allocation (not total system memory). Each fold accesses only its own permitted IDs. The nine head training runs took 34.7 summed seconds including their recorded development checks and final diagnostics; extraction, process startup, and outer evaluation are additional. LatinBERT is not loaded during head training. Each head contains about 1.58 MB of float32 weights.

Checks verify identity initialization, gradients reaching both added layers, unchanged cached inputs, sampler metadata, poem-group separation, unchanged base checkpoint, exact selected-checkpoint development reproduction, independent forward-formula reproduction of exported test vectors, and fresh LatinBERT encoding through the public inference command. The original test embeddings reproduce the preceding base scores.

- [Experiment plan](experiment_plan.json), [preflight checks](preflight_checks.json), [feature-cache manifest](cache_manifest.json)
- [Full results](test_results.json), [verification](verification.json), [public inference check](inference_check.json), [checkpoint lock](selection_locked.json)
- [Training and evaluation code](experiment.py), [head architecture](head.py), [inference command](infer.py)
- [Fixed test passages](test_design.json), [fixed development samples](probe_designs.json)

For reproduction from the workspace root, run `experiment.py` with stages `prepare`, `cache`, `train`, and `evaluate` in that order in a fresh output copy. Existing plans/results are protected from overwrite. The code expects the existing corpus and `work/model`; outer evaluation reuses the preceding `latinbert-topic-transfer/base_test_embeddings.npz`. The bundle contains the nine heads, test vectors, manifests, scripts, and reports; it excludes the base model, corpus, and regenerable training cache. The `support/` directory snapshots the prior tokenization, data-loading, loss, and scoring helpers. Its historical command-line entry points are not used in this experiment.

For new normalized two-line passages, run `infer.py --input pairs.jsonl --output vectors.npz --head runs/RUN_NAME/head.safetensors`. Select the intended fold explicitly. No universal production head has been chosen based on test performance.
