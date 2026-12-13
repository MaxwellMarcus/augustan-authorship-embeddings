# LatinBERT authorship adapter · Propertius held out

**The first fine-tuning run completed successfully on the laptop, but did not demonstrate transfer to the unseen author.** It trained a small adapter, selected update 600 using validation poems only, and then evaluated Propertius. Propertius same-author verification AUC changed from **0.533 to 0.496**—approximately chance. This checkpoint is an experimental artifact, not a validated authorship detector for Book III.

[Adapter weights](best_adapter/adapter_model.safetensors) · [Adapter configuration](best_adapter/adapter_config.json) · [Training manifest](run_manifest.json) · [Full test results](test_results.json) · [Verification](verification.json)

## Laptop resources and model changes

The machine is an Apple M3 Pro with 18 GiB unified memory. The run used PyTorch MPS. The frozen LatinBERT weights were stored in **16-bit floating point**, with **32-bit LoRA adapters and optimizer state**. Observed MPS driver allocation peaked at **1.17 GB** at the logged intervals. This is GPU allocation, not the whole computer's memory use; GPU allocation and process RSS overlap on unified-memory hardware and should not be added together.

Only **98,304 parameters (0.088%)** were trainable. Rank-8 adapters with scale 16 were attached to attention query and value projections in transformer layers **9–12** (zero-based indices 8–11). Embeddings, the lower eight layers, layer norms, feed-forward weights, and every original base-model parameter remained frozen. A hash over all frozen parameters before and after training matched.

LoRA and quantization solve different problems: LoRA limits what is trained; quantization compresses stored weights. Here the base weights require roughly 223 MB at 16 bits, and the adapter weights occupy about 0.4 MB. Aggressive 4-bit quantization was unnecessary for this measured memory footprint. The installed bitsandbytes 0.42 build reports no GPU support on this machine; the run used ordinary AdamW and did not upgrade the system stack or offload training to a remote GPU. This is a local compatibility decision, not a claim that newer Apple quantization software cannot work. [LoRA paper](https://arxiv.org/abs/2106.09685); [PEFT versioned configuration reference](https://huggingface.co/docs/peft/v0.15.0/package_reference/lora).

## Training design

One encoder produces a normalized 768-dimensional vector for each pair of lines. It uses the final layer, averages subtokens so each word contributes equal total weight, and excludes special tokens. There is no ensemble and no forced-choice author classifier.

The objective is supervised contrastive learning: bring together passages from the same author and push apart passages from different authors. Each microbatch contains four different poem/book groups from each of two authors. Positive pairs therefore never come from two nearby passages of the same poem. All negative examples within a microbatch share the same meter. The sampler approximately matches word counts, samples poem groups uniformly, and balances authors within each meter. [Supervised contrastive learning paper](https://arxiv.org/abs/2004.11362).

Every optimizer update combines one eight-example elegiac microbatch and one eight-example hexameter microbatch. This gives equal weight to the two meters; it does not mean the four authors have equal overall exposure. Ovid participates in both meters. The training authors were Tibullus, Ovid, Virgil, and Horace. Only Tibullus and Ovid supply elegiac training examples.

During training, each word outside the saved function-word list has a 25% probability of being replaced by a mask token. This discourages dependence on particular names and subject words while preserving function words and their positions. It is a heuristic augmentation: it neither identifies every content word correctly nor guarantees topic-independent style. Evaluation uses unmasked inputs. Base dropout is disabled in the frozen lower eight layers; upper-layer dropout and 5% adapter dropout provide additional regularization during training.

The inputs use `[CLS] line 1 [SEP] line 2 [SEP]`, with separate segment identifiers. The corpus's normalization and author-signature neutralization are retained. Author labels, titles, references, and filenames are never tokenized. Inputs are dynamically padded, capped at 96 tokens, and rejected rather than silently truncated if too long. The observed train/validation maximum was 32 tokens.

The optimization schedule was AdamW, initial maximum learning rate 0.0002, 30 warm-up updates, cosine decay, weight decay 0.01, and gradient clipping at 1.0. Gradient accumulation combines two microbatches. The run completed **600 updates / 9,600 passage exposures**, visiting **4,875 unique training pairs** out of 13,017 candidates. Because sampling is balanced and uses replacement, this is not a full ordinary epoch. The measured training loop, including periodic validation, took about **44 seconds**; model loading, preparation, final testing, and artifact checks are additional.

A conservative memory cap and a system-available-memory guard were set, with a 20-minute time cap and early stopping after three unimproved checks. Neither the memory nor time limit was reached. Every 100 updates, a validation score was measured and adapter checkpoints saved.

## Selection and the held-out test

Propertius supplied **zero training or validation examples**. All 92 Propertius poem groups were reserved for final evaluation; at most four eligible pairs were sampled per group, giving 367 Propertius inputs. The original disputed Book III poems, Sulpicia targets, anonymous challenges, and Grattius were not used in this run.

Poem/book groups remained intact across all splits. The selected checkpoint maximized the mean validation AUC over five author/meter categories. This criterion was fixed before testing and weights hexameter categories three-fifths overall. Validation improved from **0.518 to 0.634**. The selected checkpoint was update 600. Propertius test embeddings were computed only after writing `selection_locked.json`; no subsequent training or checkpoint change used these results.

For verification, positives compare different poem groups by the same author; negatives compare other authors in the same meter, with approximately matched word counts. AUC measures how well cosine similarity separates these comparisons: **0.5 is chance ranking, 1.0 is perfect ranking**. It is not percent accuracy or the probability a disputed poem belongs to an author.

| Final test category | Original encoder AUC | Adapted encoder AUC |
|---|---:|---:|
| hexameter · Horace | 0.570 | 0.899 |
| elegiac · Ovid | 0.514 | 0.565 |
| hexameter · Ovid | 0.658 | 0.815 |
| elegiac · Propertius | 0.533 | 0.496 |
| elegiac · Tibullus | 0.337 | 0.391 |
| hexameter · Virgil | 0.595 | 0.750 |

The overall six-category mean improved from 0.535 to 0.653, but that aggregate masks the failed Propertius transfer. Gains are strongest in hexameter categories. They could include genre or topic distinctions; the experiment does not establish that all gains are author-specific style.

Propertius has 2,202 sampled comparison records, repeatedly using the same 367 inputs and 92 poem groups. These are **not 2,202 independent trials**. The Tibullus known-author test has only two poem groups, so its result is especially unstable. No confidence interval, calibrated rejection threshold, or authorship probability is claimed. The baseline and adapted encoders use exactly the same preprocessing, pooling, precision, and test comparisons.

This result establishes that the resource-efficient pipeline works; it does not establish that this objective and corpus produce useful embeddings for an unseen elegist. The main constraints are the two-author elegiac training set, very short inputs, a validation criterion dominated numerically by hexameter categories, and residual topic/work effects. These are plausible explanations, not isolated causal findings. There is no evidence here that quantization is the limiting factor—we did not use 4-bit quantization.

For another experiment, I would predefine an elegy-focused validation criterion and a stronger cross-work or inner held-out-author test before changing training. Now that Propertius results have been inspected, further method choices informed by this result are exploratory; a fresh independent author test would be needed for a strong confirmation. No Book III attribution was attempted with this unsuccessful transfer checkpoint.

## Saved artifacts and use

- `best_adapter/`: selected adapter weights and configuration; approximately 0.4 MB of weights.
- `last_adapter/`: final checkpoint, also update 600 in this run.
- `embed.py`: reloads the local base model plus adapter and produces embeddings from corpus-format `id` and `model_text` JSONL records.
- `train.py`, `function_words.txt`, `requirements.txt`: training implementation, augmentation vocabulary, and recorded dependency versions.
- `training_log.jsonl`, `validation_history.json`, `baseline_validation.json`: progress and selection evidence.
- `validation_design.json`, `test_design.json`, `test_embeddings.npz`: exact sampled examples/comparisons and baseline/adapted test vectors.
- `run_manifest.json`, `selection_locked.json`, `verification.json`: provenance, resource measurements, and checks.

The base model is the existing local `latincy/latin-bert` snapshot at revision `9059203ef18c6f284ef4524e15e325cfab567472`. It is not duplicated in this package. The checkpoint is compatible with the recorded PyTorch/Transformers/PEFT versions. Frozen base parameters were unchanged, all saved embeddings are finite and unit normalized, and a fresh adapter reload reproduced the first test batch **exactly** (maximum absolute difference 0.0).

Example from the project root:

```sh
work/venv/bin/python outputs/latinbert-propertius-heldout/embed.py \
  --input your_normalized_two_line_inputs.jsonl \
  --output work/your_embeddings.npz \
  --base-model work/model
```

The training optimizer state is retained separately under the project's `work/` directory. The portable adapter is sufficient for inference; exact training resume is not exposed as a command-line feature in this first implementation. Re-running training would overwrite this experiment, so preserve the artifact directory first.

“Held out” refers to this supervised experiment. LatinBERT may have seen Propertius during pretraining. Text-source licensing and provenance remain in the corpus manifest; the base model's MIT notice is included as `BASE_MODEL_LICENSE`.
