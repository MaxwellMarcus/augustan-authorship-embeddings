# LatinBERT: intermediate capacity, earlier stopping

The intermediate adapter's selected checkpoint scores 0.527 on Propertius, compared with 0.512 for the previous large adapter and 0.570 for untouched LatinBERT.

The observed training–validation gap fell from 0.222 to 0.055. A smaller gap is encouraging only alongside retained held-out performance; it can also reflect underfitting. On unseen poems by the familiar elegiac authors, AUC fell from 0.695 to 0.606. The new model does not establish an improvement over untouched LatinBERT on the held-out author. Reducing overtraining does not by itself solve transfer to an unfamiliar author.

![Training curves and test results](training_curves.png)

## What we learned from the earlier attempts

The first short run adapted 98,304 parameters and stopped after 600 updates. Extending that same small architecture later raised development AUC to 0.733. Its weak initial result therefore cannot be attributed to capacity alone. The large architecture adapted 2,654,208 parameters: development AUC was already 0.755 at update 500, peaked at 0.778 at update 2,500, and declined to 0.655 by update 4,000. Its selected checkpoint scored 1.000 on the fixed training probe but 0.695 on unseen poems by known authors, and 0.512 on Propertius under the query-based measure.

A training AUC of 1.0 means perfect ranking on that sampled training comparison set, not perfect accuracy on every passage. The gap to held-out results and declining validation performance support overfitting; the training score alone would not prove it.

## The intermediate experiment

| Setting | First small architecture | Previous large architecture | New intermediate architecture |
|---|---:|---:|---:|
| Trainable parameters | 98,304 | 2,654,208 | 393,216 |
| Adapted layers | Top 4 | All 12 | Top 8 |
| LoRA rank | 8 | 16 | 16 |
| Adapted projections | Query/value | Query/key/value and dense projections | Query/value |
| LoRA dropout | 0.05 | 0.05 | 0.15 |
| AdamW weight decay | 0.01 | 0.01 | 0.05 |
| Passages per update | 16 | 48 | 48 |
| Validation interval | 500 updates in extended run | 500 updates, plus update 600 | 100 updates |

The new model starts from the untouched base. Base weights remain frozen in float16 on MPS; the adapters use float32. No integer quantization was applied. Quantization would change memory use and numerical precision, so it is not the overtraining control in this experiment. Peak observed MPS driver memory was **1.26 GB**; this is not total process or system memory.

The learning rate is 0.0001, with 100 warmup updates and cosine decay over a maximum of 2,400 updates. Content-word masking remains 25%; the same function-word list, two-line input normalization, and word-balanced embedding pooling are used. The contrastive loss and batch size match the previous large trial. Each microbatch contains two authors and four poems per author, with three couplets per poem. Same-poem pairs are excluded from positive comparisons and the contrastive denominator. Half the microbatches are elegiac and half hexameter. Couplet lengths are preferentially matched within two words, with the same training fallback as before.

This is a bundled recipe change, with a new random seed. It does not isolate the causal contribution of capacity, dropout, weight decay, duration, or randomness.

## Stopping and selection, fixed before training

Validation uses exactly the previous held-out poems, with the previous meter- and length-matched query AUC: 197 love-elegy couplets from 9 poems (2 Tibullus, 7 Ovid). The fixed training probe contains 573 couplets from 49 poems. With so few development poems, checkpoint rankings can be noisy; these are not hundreds of independent validation observations. Four checks without a gain exceeding 0.003 trigger stopping, first eligible at update 500. The selected checkpoint is the **earliest within 0.005 AUC of the highest observed validation score**; the untouched baseline is eligible. The training probe is diagnostic and never selects the model.

Training ended at **1,400 updates** (validation_plateau); the selected checkpoint is **update 900**. The highest development AUC was 0.7745; the chosen checkpoint scored 0.7700. The run made 67,200 passage presentations, covering 11,231 distinct training pairs. The most repeated pair appeared 151 times. Training plus its validation checks took 4.9 minutes.

The 49,152-parameter preliminary run in `../latinbert-regularized/` had already stopped at update 200 before the intermediate-capacity revision launched. It barely changed validation AUC and retained the baseline. It was superseded; no Propertius evaluation was run for it.

## Results on identical samples

AUC is a ranking measure: 0.5 is chance and 1.0 is perfect ranking for the specified comparisons. These are not probabilities of historical authorship.

| Measurement | Untouched base | Previous large | New intermediate |
|---|---:|---:|---:|
| Training love-elegy probe | 0.525 | 1.000 | 0.825 |
| Development love elegy | 0.542 | 0.778 | 0.770 |
| Unseen poems, known elegiac authors | 0.548 | 0.695 | 0.606 |
| Propertius, query measure | 0.570 | 0.512 | 0.527 |
| Propertius, original pair measure | 0.533 | 0.471 | 0.508 |

The query measure compares Propertius passages with other Propertius poems versus Ovid's *Amores* and Tibullus, matching meter and word count within two words. Reference poems receive equal weight within each label; anchor poems then receive equal weight. The original pair measure uses the frozen comparison list from the first experiment, including its broader elegiac references. They answer different questions and are reported separately, without combining them into an ensemble score.

| Propertius query negatives | Base | Previous large | Intermediate |
|---|---:|---:|---:|
| Ovid Amores only | 0.545 | 0.486 | 0.522 |
| Tibullus only | 0.628 | 0.576 | 0.536 |

## What this supports—and what remains unresolved

The new model does not establish an improvement over untouched LatinBERT on the held-out author. Reducing overtraining does not by itself solve transfer to an unfamiliar author. The query-score change is +0.0151 relative to the previous large model and -0.0432 relative to the base. The training–validation gap is descriptive: the probes contain different poems and sample sizes, although the same fixed probes are used across runs.

Propertius remains excluded from supervised training and checkpoint selection, and no disputed Book III texts enter either. However, Propertius has been examined in earlier experiments, so this is an exploratory reused test, not a pristine confirmation. He may also have appeared in LatinBERT's original pretraining. Development still contains familiar authors, and there are only two securely labeled elegiac training authors, Ovid and Tibullus. This design cannot establish that the learned distinctions generalize to every unfamiliar elegist. No attribution of Sulpicia or Book III is made here.

## Reproducibility

The frozen base weights were checked unchanged. Train, development, and test poem groups are disjoint. Exported embeddings are finite and normalized; the independent inference script reproduces them, and reloading the chosen adapter reproduces its validation score. See [verification.json](verification.json).

- [Fixed experiment plan](experiment_plan.json)
- [Manifest and resource use](manifest.json)
- [Checkpoint selection lock](selection_locked.json)
- [Full training and validation trajectory](validation_history.json)
- [Full test results and conditional anchor-poem bootstrap](test_results.json)
- [Training code](train.py), [model and metric helpers](model_utils.py), [evaluation code](evaluate.py), [inference code](embed.py)
- [Adapter configuration](best_adapter/adapter_config.json)

The conditional bootstrap resamples anchor poems only, holding shared reference passages fixed. It omits uncertainty from reference sampling, training randomness, and historical labels. It should not be treated as a full independent confidence interval. The bundle includes the scripts, adapter, scores, and vectors; it relies on the existing corpus, fold, and local LatinBERT files for rerunning. Source hashes are recorded in the manifest and plan.
