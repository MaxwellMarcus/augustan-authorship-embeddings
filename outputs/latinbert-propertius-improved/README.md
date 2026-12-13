# A larger, longer LatinBERT authorship experiment

The new training improves development performance, but does not consistently improve Propertius verification over unadapted LatinBERT. The revised training still fails the unseen-author test.

**Selected model:** Larger adapter, update 2,500, chosen using love-elegy validation AUC alone. Propertius was excluded from all supervised training and checkpoint/configuration selection. Because its results were inspected in the earlier pilot, this is an **exploratory test**, not a fresh blind validation.

## What went wrong in the first attempt

1. **The training budget was very small.** Only 98,304 parameters (0.088% of the model) were trainable, in the top four layers, for 600 optimizer updates. The learning rate decayed to zero within that short run. Low memory use itself is not evidence of failure; the limited adaptation and training budget were testable concerns.
2. **The selection score rewarded the wrong successes.** Three of five validation strata were hexameter. Their improvements dominated the headline score. Elegiac validation AUC only rose from about .528 to .541, while the original Propertius AUC fell from .533 to .496.
3. **The learned representation did not separate the unseen elegist.** In the original adapted test embeddings, Propertius cross-poem similarity averaged .863 within author and .864 to other elegists. This is a lack of author separation; it does not by itself prove which training choice caused it.
4. **The supervision is narrow.** Only Tibullus and Ovid supply elegiac training labels. Horace and Virgil expand hexameter supervision, but can also offer easier work/genre distinctions. More updates cannot create more independent author styles.
5. **Two lines are a noisy sample.** A couplet can primarily express a particular topic or rhetorical move. We retain the requested two-line unit rather than silently improving scores by giving the model whole poems.

## What changed

We ran a longer small-adapter control, then two larger alternatives. The larger adapter trains 2,654,208 parameters—27 times the original count—using rank-16 LoRA on query, key, value, attention output, and both feed-forward transformations in all 12 layers. The frozen base remains fp16; adapters and optimizer states use fp32. There is no additional quantization.

The larger trials process 24 couplets per microbatch, with two microbatches per update. The control uses eight. Every positive comparison crosses poem groups, and negative comparisons use the same meter. Three examples from each of four poems per author increase the larger batches without treating passages within one poem as independent author evidence. Non-function words are randomly masked with probability .25 during training; evaluation uses intact text. This masks approximately 17–19% of all words under the current function-word list (see `masking_audit.json`). Most content words remain visible. This is a topic-reduction heuristic, not a guarantee that content has disappeared.

The margin trial asks each positive to exceed a negative by .10 cosine units; satisfied comparisons stop contributing to the loss. It also spends 50% of exposures on Tibullus versus Ovid's *Amores*, 25% on broader elegy, and 25% on hexameter. This tests a plausible alternative to continually compressing each author into a tight cluster. It changes loss and sampling together, so its outcome cannot isolate their individual effects.

All trials had a 6,000-update budget. The larger trials could stop after at least 2,500 updates and four development checkpoints without improvement. Each keeps its best validation checkpoint, including the unadapted starting point if necessary. The original and longer controls differ in their learning-rate horizon; this is a test of a longer training regimen, not merely adding identical updates after a zero learning rate.

| Trial | Trainable parameters | Microbatch | Updates run | Selected update | Validation AUC | Peak MPS GB | Elapsed minutes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Longer control | 98,304 | 8 | 6,000 | 4,500 | 0.733 | 1.18 | 7.0 |
| Larger adapter | 2,654,208 | 24 | 4,398 | 2,500 | 0.778 | 1.92 | 45.7 |
| Margin + elegy focus | 2,654,208 | 24 | 1,502 | 500 | 0.759 | 1.92 | 46.1 |

![Training and memory curves](training_curves.png)

Run endings: **longer control — step_limit**; **larger adapter — time_limit**; **margin trial — time_limit**. Each trial also had a 45-minute elapsed-time stopping check between updates and a 1 GB minimum-available-system-memory safeguard. The later part of the larger-adapter trial overlapped with the margin trial, so their durations are not additive. Stars mark selected checkpoints. Elapsed times include pauses or periods of slow progress and should not be interpreted as active GPU-compute time. Neither larger trial completed the full 6,000-update budget; the margin trial also ended before its 2,500-update early-stopping eligibility point.

Memory figures are sampled, per-process MPS driver allocations. They overlap with process resident memory on this unified-memory Mac and must not be added to it. This machine has 18 GiB total; the first new run began with approximately 4.2 GB available. We raised the MPS allocation limit, monitored system availability, and did not allocate unused memory merely to reach a target. A 12 GB footprint is not intrinsically more capable than a smaller adapter.

## How selection works

The primary development measure uses only **Tibullus and Ovid's Amores** from the existing validation split: two Tibullan poems and seven Ovidian poems, up to 24 couplets per poem (197 total). For each query couplet, same-author positives must come from another poem. Negatives share its meter and differ by no more than two words in length; positives meet that same length condition. Candidate poems receive equal total weight within each label. Query scores are averaged by poem and then equally by author.

This is one embedding model with one cosine similarity, not an ensemble of unrelated tests. AUC measures ranking discrimination, with .5 representing chance; it is not the probability that two poems have the same author. The legacy measure is retained to compare against the first experiment, and the query measure checks a different weighting of the same cosine scores.

The selection design and trial settings were written to `experiment_plan.json` before training. The global winner and adapter hash were written to `selection_locked.json` before any new test embeddings. An evaluation extension, recorded before test access, scores all fixed variants after locking the winner; it does not permit selecting a different model from the test results. This tests whether the objective changes unseen-author transfer differently from development performance. The original adapter scores 0.560 on the new development design; this retrospective reference did not reopen model selection. Only two Tibullus development poems make checkpoint selection uncertain, and trying three variants can overfit this small development set.

## Test results

All entries below use the same 467 test couplets selected in the original experiment, including 367 Propertius couplets from 92 poem groups. Known-author test poems are separate from training and development. Propertius is absent from supervised adaptation; its absence from the base model's pretraining is not established.

| Encoder | Known love-elegy query AUC | Propertius: original measure | Propertius: query measure |
|---|---:|---:|---:|
| Unadapted LatinBERT | 0.548 | 0.533 | 0.570 |
| Original 600-update adapter | 0.500 | 0.496 | 0.507 |
| Longer control (validation-selected) | 0.660 | 0.525 | 0.550 |
| Margin + elegy focus | 0.673 | 0.508 | 0.524 |
| Larger adapter **(selected)** | 0.695 | 0.471 | 0.512 |

The original measure reproduces the original fixed random comparison design: same-author cross-poem positives and same-meter negatives. The query measure uses all length-matched eligible comparisons in the selected sample, with equal poem weights. Its Propertius negatives are Tibullus and Ovid's *Amores*, a tighter genre comparison. These measures have different weighting and negative pools and should not be directly subtracted from each other.

On the Propertius query measure, the selected model's mean change from unadapted LatinBERT is -0.058. A bootstrap resampling the 92 query poems gives a conditional 95% interval of [-0.067, -0.049]. **This holds the reference bank fixed:** passages serve as both queries and references, and reference, training-seed, and historical-label uncertainty are not captured. It is not a full independent-sample confidence interval.

Propertius query AUC against each negative author separately: selected versus Ovid's *Amores* **0.486**, and versus Tibullus **0.576**. This reveals whether a combined result is driven by distinguishing just one author.

Small differences from the previous published scores can occur because this comparison re-embeds all models with the same batch size under fp16. The original saved results remain unchanged in the earlier output directory.

The selected model scores 1.000 on a fixed sample of training love-elegy passages and 0.778 on development passages, a gap of 0.222. Different poem samples contribute to this gap; it is descriptive evidence about generalization, not a causal estimate of memorization.

## What these experiments diagnose

The larger model achieves **1.000 training AUC**, **0.778 development AUC**, and **0.695 on new love-elegy poems by known authors**, but only **0.471 on the original Propertius measure**. The unadapted baseline scores 0.533 on that same Propertius measure. This pattern supports over-specialization to the training authors. It does not establish how much comes from topic, vocabulary, or authentic but non-transferable style distinctions.

The ranking of the training variants reverses across tasks: validation favors the larger adapter, then the margin variant, then the longer small adapter; the original Propertius test favors the longer small adapter, then the margin variant, then the larger adapter. Thus even the improved, genre-matched development measure is an inadequate proxy for unseen-author transfer: every development author was represented in training.

The separate negative-author comparison is especially informative. The selected model is near chance against Ovid's *Amores* (0.486), while somewhat better against Tibullus (0.576). The margin variant is also at chance against Ovid (0.499). The proposed gentler objective has not solved the transfer problem in this run. Neither improved objective nor extra capacity should be described as a successful Propertius result.

These outcomes justify changing the supervision and the validation task before further scaling. We need enough securely labeled elegiac authors to reserve a whole author for development while still training on multiple comparable writers, followed by a separate unseen-author test. With only two elegiac training authors, that design is currently impossible within the existing training pool. The margin trial was time-limited, so this result does not rule out every possible margin-based training regimen.

## What the result permits

The new training improves development performance, but does not consistently improve Propertius verification over unadapted LatinBERT. The revised training still fails the unseen-author test. Even a useful improvement would support further validation rather than establish authorship of the disputed poems. The experiment does not establish that an arbitrary new writer will form a coherent cluster, nor that closeness to a named poet proves identity. It cannot infer the writer's sex or identify Sulpicia by name. We have not applied these new adapters to Book III.

A stronger next validation would rotate the held-out author, using a fully specified training recipe and an untouched evaluation set. The elegiac bottleneck remains: removing another elegist leaves too few same-meter author labels. Additional securely attributed, comparable poetry or a deliberately broader-era training study would address that limitation more directly than memory alone. Replication across training seeds and poem splits is also needed before treating small gains as stable.

## Relation to established methods

[LoRA](https://arxiv.org/abs/2106.09685) adapts low-rank weight updates while freezing the pretrained model. It allows substantial changes across the encoder without storing gradients and optimizer states for all base parameters. Our use of it is a resource choice, not a claim that it is optimal for Latin authorship.

[Learning Universal Authorship Representations](https://aclanthology.org/2021.emnlp-main.70/) shows that authorship representations can transfer across domains, but transfer varies materially with the domains. [Addressing Topic Leakage in Cross-Topic Evaluation for Authorship Verification](https://aclanthology.org/2024.tacl-1.75/) documents misleading evaluation caused by topic leakage. These motivate the poem-disjoint split, genre-matched development measure, and caution about transferring from familiar authors to Propertius. Our genre controls do not implement that paper's full topic-sampling method or prove topic invariance.

## Files and reproduction

- `train.py`: training engine; `experiment_plan.json`: fixed comparison plan.
- `long_control/`, `larger_adapter/`, `margin_elegy/`: manifests, logs, development histories, best and last adapters.
- `best_adapter/`: single selected encoder adapter; `embed.py`: reusable two-line inference.
- `evaluate.py`: selection lock, test scoring, conditional poem bootstrap, and verification.
- `test_results.json`, `test_embeddings.npz`, `test_design.json`: full scores and reusable embeddings.
- `verification.json`: finite unit vectors, frozen base checks, split separation, and independent inference-path reproduction.

Use the existing local LatinBERT base model at `work/model`, revision `9059203ef18c6f284ef4524e15e325cfab567472`. The base model itself is not duplicated in this output bundle. Run with the existing `work/venv/bin/python`; `requirements.txt` records dependency versions. Training refuses to overwrite a completed trial. To retrain, copy the code and inputs into a fresh output directory preserving the workspace structure, or explicitly archive a trial directory first.

```sh
work/venv/bin/python outputs/latinbert-propertius-improved/train.py --trial long_control
work/venv/bin/python outputs/latinbert-propertius-improved/train.py --trial larger_adapter
work/venv/bin/python outputs/latinbert-propertius-improved/train.py --trial margin_elegy
work/venv/bin/python outputs/latinbert-propertius-improved/evaluate.py
```

The input corpus and source licenses remain in the previously delivered Augustan corpus. No new historical text was downloaded for this experiment.
