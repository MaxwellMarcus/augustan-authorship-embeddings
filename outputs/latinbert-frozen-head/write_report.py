"""Build the report and portable head/code bundle from completed experiment artifacts."""
import os,json,zipfile
from pathlib import Path
P=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(P.parents[1]/'work/mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import markdown

def read(name):return json.loads((P/name).read_text())
def main():
    plan=read('experiment_plan.json');r=read('test_results.json');s=r['summary'];macro=r['macro'];folds=plan['folds'];seeds=plan['seeds']
    manifests={name:read(f'runs/{name}/manifest.json') for name in r['runs']}
    lengths=r['matched_length_macro'];cache=read('cache_manifest.json')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    gray='#697785';teal='#087f80';orange='#ae613c'
    fig,axs=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for ax,h in zip(axs,folds):
        ax.bar([0,1],[s[h]['base_auc'],s[h]['head_mean_auc']],color=[gray,teal],width=.6,alpha=.8)
        ax.scatter(np.array([-.12,0,.12])+1,s[h]['head_seed_auc'],color=teal,edgecolor='white',zorder=3)
        ax.set(title=f'{h} excluded',xticks=[0,1],xticklabels=['Original embeddings','Added layers'],ylim=(0,1),ylabel='Author verification AUC')
        ax.axhline(.5,color='#aaa',ls='--',lw=1)
    fig.suptitle('Frozen LatinBERT + trainable head · dots are three seeds',fontsize=15)
    fig.savefig(P/'author_transfer.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(12,4),layout='constrained');lengthrows=[]
    for ax,h in zip(axs,folds):
        base=[r['base'][h]['matched_length'][str(k)]['auc'] for k in [1,2,3]]
        vals=np.array([[r['runs'][f'{h.lower()}_{seed}']['matched_length'][str(k)]['auc'] for k in [1,2,3]] for seed in seeds])
        ax.plot([2,4,6],base,'o-',color=gray,label='Original embeddings');ax.plot([2,4,6],vals.mean(0),'o-',color=teal,label='Added layers')
        ax.fill_between([2,4,6],vals.min(0),vals.max(0),color=teal,alpha=.15)
        ax.set(title=f'{h} excluded',xticks=[2,4,6],xlabel='Lines',ylim=(0,1),ylabel='Author verification AUC');ax.axhline(.5,color='#aaa',ls='--',lw=1)
        for i,k in enumerate([1,2,3]):lengthrows.append(f'| {h} | {2*k} | {base[i]:.3f} | {vals.mean(0)[i]:.3f} |')
    axs[0].legend(frameon=False,fontsize=8);fig.suptitle('Matched passages across lengths · shading is seed range, not a confidence interval',fontsize=13)
    fig.savefig(P/'passage_length.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for ax,h in zip(axs,folds):
        for seed in seeds:
            name=f'{h.lower()}_{seed}';hist=read(f'runs/{name}/development_history.json');m=manifests[name]
            line,=ax.plot([x['step'] for x in hist],[x['validation']['auc'] for x in hist],alpha=.8,label=str(seed))
            ax.scatter([m['selected_step']],[m['selected_validation_auc']],color=line.get_color(),s=48,edgecolor='white',zorder=4)
        ax.set(title=f'{h} excluded',xlabel='Training updates',ylabel='Known-author development AUC',ylim=(0,1));ax.axhline(.5,color='#aaa',ls='--',lw=1)
    axs[0].legend(frameon=False,fontsize=8);fig.suptitle('Early stopping uses different poems by familiar authors · dots mark saved heads',fontsize=13)
    fig.savefig(P/'development.png',dpi=180);plt.close(fig)
    primary='\n'.join(f'| {h} | {v["base_auc"]:.3f} | {v["head_mean_auc"]:.3f} | {v["head_mean_auc"]-v["base_auc"]:+.3f} | {v["prior_lora_control_mean_auc"]:.3f} | {v["prior_lora_topic_mean_auc"]:.3f} |' for h,v in s.items())
    seedrows=[]
    for name,m in manifests.items():
        seedrows.append(f'| {m["held_author"]} | {m["seed"]} | {m["selected_step"]} / {m["completed_updates"]} | {m["selected_training_auc"]:.3f} | {m["selected_validation_auc"]:.3f} | {r["runs"][name]["primary"]["auc"]:.3f} |')
    wins=sum(s[h]['head_mean_auc']>s[h]['base_auc'] for h in folds)
    seedwins=sum(v>s[h]['base_auc'] for h in folds for v in s[h]['head_seed_auc'])
    seconds=sum(m['training_seconds'] for m in manifests.values())
    conclusion=f'The frozen-encoder head scores {macro["head_mean_auc"]:.3f} versus {macro["base_auc"]:.3f} for the original embeddings on the primary single-couplet test. It improves the mean in {wins} of three excluded-author folds ({seedwins} of nine seed comparisons).'
    body=f'''# Frozen LatinBERT with an authorship network

**{conclusion}**

This round does not improve overall single-couplet transfer over untouched LatinBERT. The architecture preserves LatinBERT completely and learns only a small network after its embeddings. All nine runs are complete. The scores measure author similarity, not the probability that a particular historical author wrote a poem. No disputed Book III poem was used or attributed.

![Author transfer results](author_transfer.png)

## Primary results

AUC measures whether a passage is more similar to another poem by the same excluded author than to a different author's poem of the same meter and similar length. Chance is 0.5. Head values average three separately trained seeds; inference uses a single chosen head, not an ensemble.

| Excluded author | Original embeddings | Frozen encoder + head | Change | Earlier LoRA control | Earlier LoRA topic |
|---|---:|---:|---:|---:|---:|
{primary}
| Equal-author mean | {macro['base_auc']:.3f} | {macro['head_mean_auc']:.3f} | {macro['head_mean_auc']-macro['base_auc']:+.3f} | {macro['prior_lora_control_mean_auc']:.3f} | {macro['prior_lora_topic_mean_auc']:.3f} |

The original embeddings and head use exactly the same fixed test passages, poem partitions, reference passages, and scoring code. The earlier LoRA figures use these same test samples too, but are contextual comparisons: this round also changes masking, the optimizer schedule, and checkpoint selection. It is not a controlled estimate of changing architecture alone.

## Architecture

```text
Two normalized Latin lines
    → original LatinBERT, completely frozen and in evaluation mode
    → equal-word mean of last-layer token states, then normalize (768 numbers)
    → small residual network: 768 → 256 → 768
    → normalize → cosine similarity between passages
```

The residual branch applies LayerNorm without learned parameters, a dense layer, GELU activation, 20% dropout, and a second dense layer. Its output is added to the original vector. The second layer starts at zero, so the initial model returns the original embeddings. Both dense layers then learn; there are **{plan['trainable_parameters']:,} trainable parameters**. No LoRA module is attached, no LatinBERT layer is updated, and there is no integer quantization. Frozen encoding uses float16 on this Mac's MPS device; the head trains in float32 on CPU.

The aim is a reusable authorship similarity space. A classifier restricted to the known author names would not itself answer whether two poems belong to the same previously unseen author. Here, different poems by the same training author are positive pairs; different authors are negative pairs. Cosine similarity of the transformed embeddings remains the only inference score.

Freezing preserves the pretrained representation, but it does not guarantee authorship information survives mean pooling or that the added network will use style rather than content. The head can still overfit our small author set. This follows the fixed-feature-extractor approach described in [PyTorch's transfer-learning tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial).

## Training and checkpoint selection

Each update averages two supervised contrastive losses, one from elegiac couplets and one from hexameter pairs. Each microbatch contains two authors, four distinct poems per author, and three couplets per poem (24 inputs). All same-poem comparisons are excluded. Random sampling prefers lengths within two words of a common target, with fallback when too few candidates exist. Author pairs cycle within meter. The temperature is 0.1.

Cached embeddings are unmasked. Regularization comes from head dropout, AdamW weight decay 0.05, identity initialization, and early stopping. Learning rate rises to 0.0003 over 100 updates and stays constant. The maximum is 3,000 updates. Every 100 updates, evaluate a pre-existing fixed development sample of separate poems by the known authors. Save a checkpoint only when macro author-verification AUC improves by more than 0.002; stop after five checks without such an improvement. The unchanged initial model is an eligible checkpoint. Training-probe scores are diagnostics, not a selection criterion.

These rules and the architecture were recorded before training. All nine selected head hashes were locked before any current-run outer-author scoring. Development selection can itself overfit a small validation set; its scores are not independent accuracy estimates. The test authors were inspected in earlier experiments, so this remains exploratory rather than a fresh confirmation.

![Development curves](development.png)

| Excluded author | Seed | Selected / completed updates | Selected train-probe AUC | Selected development AUC | Outer-author AUC |
|---|---:|---:|---:|---:|---:|
{chr(10).join(seedrows)}

## More than one couplet

![Passage length](passage_length.png)

Every encoder input remains two lines. For longer comparisons, average two or three transformed couplet vectors and normalize. On a separate matched sample, two- and four-line inputs are prefixes of six-line blocks with identical starts and poem sets. Blocks never cross a poem, document, or gap. Reference length tolerance is two words per couplet.

| Excluded author | Lines | Original embeddings | Frozen encoder + head |
|---|---:|---:|---:|
{chr(10).join(lengthrows)}

Equal-author mean AUC on the matched sample is {lengths['1']['head']:.3f} at two lines, {lengths['2']['head']:.3f} at four, and {lengths['3']['head']:.3f} at six. The corresponding original-embedding scores are {lengths['1']['base']:.3f}, {lengths['2']['base']:.3f}, and {lengths['3']['base']:.3f}. These differ from the primary two-line scores because the passage sample differs. The length experiment excludes poems without six consecutive eligible lines and cannot establish performance for the shortest surviving poems.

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

The {cache['rows']:,} training/development-union embeddings took {cache['seconds']:.1f} seconds to cache, with {cache['peak_observed_mps_driver_GB']:.2f} GB peak observed MPS driver allocation (not total system memory). Each fold accesses only its own permitted IDs. The nine head training runs took {seconds:.1f} summed seconds including their recorded development checks and final diagnostics; extraction, process startup, and outer evaluation are additional. LatinBERT is not loaded during head training. Each head contains about 1.58 MB of float32 weights.

Checks verify identity initialization, gradients reaching both added layers, unchanged cached inputs, sampler metadata, poem-group separation, unchanged base checkpoint, exact selected-checkpoint development reproduction, independent forward-formula reproduction of exported test vectors, and fresh LatinBERT encoding through the public inference command. The original test embeddings reproduce the preceding base scores.

- [Experiment plan](experiment_plan.json), [preflight checks](preflight_checks.json), [feature-cache manifest](cache_manifest.json)
- [Full results](test_results.json), [verification](verification.json), [public inference check](inference_check.json), [checkpoint lock](selection_locked.json)
- [Training and evaluation code](experiment.py), [head architecture](head.py), [inference command](infer.py)
- [Fixed test passages](test_design.json), [fixed development samples](probe_designs.json)

For reproduction from the workspace root, run `experiment.py` with stages `prepare`, `cache`, `train`, and `evaluate` in that order in a fresh output copy. Existing plans/results are protected from overwrite. The code expects the existing corpus and `work/model`; outer evaluation reuses the preceding `latinbert-topic-transfer/base_test_embeddings.npz`. The bundle contains the nine heads, test vectors, manifests, scripts, and reports; it excludes the base model, corpus, and regenerable training cache. The `support/` directory snapshots the prior tokenization, data-loading, loss, and scoring helpers. Its historical command-line entry points are not used in this experiment.

For new normalized two-line passages, run `infer.py --input pairs.jsonl --output vectors.npz --head runs/RUN_NAME/head.safetensors`. Select the intended fold explicitly. No universal production head has been chosen based on test performance.
'''
    (P/'README.md').write_text(body)
    html=markdown.markdown(body,extensions=['tables','fenced_code'])
    (P/'report.html').write_text('''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Frozen LatinBERT authorship head</title><style>body{font:17px/1.6 system-ui,sans-serif;max-width:1100px;margin:40px auto;padding:0 24px;color:#23313b;background:#fafbf9}h1{font-size:34px;line-height:1.2}h2{margin-top:42px}a{color:#087f80}img{width:100%;height:auto}table{border-collapse:collapse;width:100%;font-size:14px;display:block;overflow:auto}th,td{padding:10px 12px;border-bottom:1px solid #dbe1df;text-align:left}th{background:#e9efec}pre{overflow:auto;padding:20px;background:#edf1ee}code{font-size:.9em}p{max-width:950px}</style></head><body>'''+html+'</body></html>')
    archive=P.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(P.rglob('*')):
            if f.is_file() and '__pycache__' not in f.parts:z.write(f,Path(P.name)/f.relative_to(P))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print(conclusion);print('ZIP MB',archive.stat().st_size/1e6)
if __name__=='__main__':main()
