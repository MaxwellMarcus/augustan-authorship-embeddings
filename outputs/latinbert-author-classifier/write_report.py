"""Generate figures, an HTML report, and an archive from the locked classifier experiment."""
import os,json,zipfile
from pathlib import Path
P=Path(__file__).resolve().parent;ROOT=P.parents[1]
os.environ['MPLCONFIGDIR']=str(ROOT/'work/mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import markdown

def read(f):return json.loads((P/f).read_text())
def main():
    result=read('test_results.json');plan=read('experiment_plan.json');summary=result['summary'];macro=result['macro'];folds=plan['folds'];seeds=plan['seeds']
    manifests={n:read(f'runs/{n}/manifest.json') for n in result['runs']};design=read('design.json')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    teal='#087e86';orange='#b36c39';gray='#71808a'
    fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,key,title,chance in [(axs[0],'known_accuracy','Classifying known authors',.25),(axs[1],'novelty_auc','Detecting an excluded author',.5)]:
        vals=[summary[h][key] for h in folds];ax.bar(np.arange(3),vals,color=teal if key=='known_accuracy' else orange,alpha=.8,width=.6)
        for i,h in enumerate(folds):
            scores=[result['runs'][f'{h.lower()}_{s}']['known_test']['balanced_accuracy'] if key=='known_accuracy' else result['runs'][f'{h.lower()}_{s}']['same_genre_novelty']['entropy_novelty_auc'] for s in seeds]
            ax.scatter(i+np.array([-.12,0,.12]),scores,s=35,color=teal if key=='known_accuracy' else orange,edgecolor='white',zorder=3)
        ax.axhline(chance,color=gray,ls='--',lw=1,label=f'Chance = {chance}');ax.set(xticks=np.arange(3),xticklabels=folds,ylim=(0,1),xlabel='Excluded author',title=title,ylabel='Balanced accuracy' if key=='known_accuracy' else 'Entropy novelty AUC');ax.legend(frameon=False,fontsize=9)
    fig.suptitle('Different tasks: recognition succeeds; unfamiliar-author rejection is weak',fontsize=14)
    fig.savefig(P/'performance.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for ax,h in zip(axs,folds):
        vals=summary[h]['unknown_mean_probabilities'];ax.bar(range(4),vals,color=teal,width=.65)
        for i,v in enumerate(vals):ax.text(i,v+.025,f'{v:.0%}',ha='center')
        ax.axhline(.25,color=orange,ls='--',label='Uniform 25%');ax.set(xticks=range(4),xticklabels=summary[h]['authors'],ylim=(0,1),title=f'{h} excluded',ylabel='Mean softmax probability');ax.tick_params(axis='x',labelsize=9)
    axs[0].legend(frameon=False,fontsize=8);fig.suptitle('Where excluded authors are assigned · averages do not show individual certainty',fontsize=13)
    fig.savefig(P/'unknown_predictions.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,conditional in zip(axs,[False,True]):
        for j,label in enumerate(['known','unknown']):
            vv=[]
            for h in folds:
                rr=[result['runs'][f'{h.lower()}_{s}'] for s in seeds]
                vv.append(np.mean([r['conditional_elegy' if conditional else 'same_genre_novelty'][label]['mean_normalized_entropy'] for r in rr]))
            ax.bar(np.arange(3)+(j-.5)*.32,vv,width=.3,color=gray if j==0 else teal,label='Known elegies' if j==0 else 'Excluded elegies')
        ax.set(xticks=np.arange(3),xticklabels=folds,ylim=(0,1),xlabel='Excluded author',ylabel='Mean normalized entropy',title='Only known elegists, renormalized' if conditional else 'All four classifier outputs')
        ax.axhline(1,color=orange,ls='--');ax.legend(frameon=False,fontsize=9)
    fig.suptitle('Per-passage uncertainty · 0 = certain, 1 = uniform',fontsize=14)
    fig.savefig(P/'uncertainty.png',dpi=180);plt.close(fig)
    rows=[];prows=[];seedrows=[];conditionalrows=[];counts=[];classrows=[]
    for h,s in summary.items():
        rows.append(f'| {h} | {s["known_accuracy"]:.1%} | {s["novelty_auc"]:.3f} | {s["word_matched_novelty_auc"]:.3f} | {s["unknown_max_probability"]:.1%} |')
        prows.append(f'| {h} | {s["known_entropy"]:.3f} | {s["unknown_entropy"]:.3f} | {s["unknown_near_uniform_fraction"]:.2%} | {s["known_false_rejection_rate"]:.1%} | {s["unknown_rejection_rate"]:.1%} |')
        rs=[result['runs'][f'{h.lower()}_{seed}'] for seed in seeds]
        for a in s['authors']:classrows.append(f'| {h} | {a} | {np.mean([r["known_test"]["per_author_accuracy"][a] for r in rs]):.1%} |')
        conditionalrows.append(f'| {h} | {", ".join(rs[0]["conditional_elegy"]["authors"])} | {np.mean([r["conditional_elegy"]["known"]["mean_normalized_entropy"] for r in rs]):.3f} | {np.mean([r["conditional_elegy"]["unknown"]["mean_normalized_entropy"] for r in rs]):.3f} |')
        for seed in seeds:
            n=f'{h.lower()}_{seed}';m=manifests[n];r=result['runs'][n]
            seedrows.append(f'| {h} | {seed} | {m["selected_step"]}/{m["completed_updates"]} | {m["training_probe"]["balanced_accuracy"]:.1%} | {m["validation"]["balanced_accuracy"]:.1%} | {r["known_test"]["balanced_accuracy"]:.1%} | {r["same_genre_novelty"]["entropy_novelty_auc"]:.3f} |')
        r=rs[0];counts.append(f'| {h} | {r["known_test"]["poems"]} | {r["same_genre_novelty"]["known"]["poems"]} | {r["same_genre_novelty"]["unknown"]["poems"]} |')
    seconds=sum(m['training_seconds'] for m in manifests.values())
    conclusion=f'The classifier recognizes known authors with {macro["known_accuracy"]:.1%} balanced accuracy on new couplets, but its excluded-author predictions are not uniform. Their average largest softmax probability is {macro["unknown_max_probability"]:.1%}. Entropy distinguishes excluded from known elegies only weakly: AUC {macro["novelty_auc"]:.3f}.'
    body=f'''# Author classification with frozen LatinBERT

**{conclusion}**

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
{chr(10).join(rows)}
| Equal-fold mean | {macro['known_accuracy']:.1%} | {macro['novelty_auc']:.3f} | {macro['word_matched_novelty_auc']:.3f} | {macro['unknown_max_probability']:.1%} |

The classifier has learned useful known-author distinctions. Its unfamiliar-author detection is much weaker. The averaged largest probability is measured on each individual passage before averaging across poems and seeds; it is not the largest element of an averaged distribution.

![Excluded-author probability distributions](unknown_predictions.png)

For example, excluded Tibullus has average probability about 46% Ovid and 50% Propertius. Nevertheless, the average largest probability on an individual Tibullus passage is about 77%. A nearly balanced aggregate over the two elegists does not mean the classifier expresses that balance on each passage.

## Does uncertainty identify the unfamiliar poems?

Normalized entropy is 0 for certainty and 1 for an exactly uniform distribution. “Near uniform” here means entropy at least 0.95, a descriptive threshold set before testing. The rejection threshold is a different quantity: each run uses the 90th weighted percentile of entropy among known-author validation love elegies, then rejects test passages strictly above it. The threshold never sees the excluded author.

| Excluded author | Known-elegy entropy | Excluded-elegy entropy | Excluded near-uniform fraction | Known false rejection | Excluded rejection |
|---|---:|---:|---:|---:|---:|
{chr(10).join(prows)}

On average the threshold rejects {macro['unknown_rejection_rate']:.1%} of excluded passages while also rejecting {macro['known_false_rejection_rate']:.1%} of known-author test elegies. That separation is too weak for reliable “none of the above” decisions. The nominal 10% validation rejection does not guarantee a 10% test false-rejection rate, especially with small validation sets reused for checkpoint selection.

![Uncertainty with and without the non-elegist output classes](uncertainty.png)

| Excluded author | Known elegist outputs retained | Known conditional entropy | Excluded conditional entropy |
|---|---|---:|---:|
{chr(10).join(conditionalrows)}

Restricting the outputs to the known elegists removes the simplistic demand that elegy be equally likely to be Virgil or Horace. Even then, individual excluded passages are not generally uniform. This is a diagnostic view of the same classifier, not a separately trained model or an extra score combined into a decision rule.

## Averaging within poems

A secondary analysis averages the probabilities from up to eight sampled couplets within each poem. Known-author balanced accuracy rises to **{macro['known_poem_accuracy']:.1%}**, and entropy-based novelty AUC rises to **{macro['poem_novelty_auc']:.3f}**. The per-fold poem-level novelty scores are {summary['Propertius']['poem_novelty_auc']:.3f} for Propertius, {summary['Tibullus']['poem_novelty_auc']:.3f} for Tibullus, and {summary['Ovid']['poem_novelty_auc']:.3f} for Ovid.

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

Only **{plan['trainable_parameters']:,} parameters** are trained. The model uses ordinary cross-entropy loss. Each batch includes four authors, four distinct poems per author, and four sampled couplets per poem. Thus author and poem sampling are balanced; short poems use within-poem replacement only when necessary. The original frozen-feature cache is reused, and LatinBERT is not loaded during CPU head training.

AdamW uses learning rate 0.001, 100 warmup updates, weight decay 0.05, and a maximum of 3,000 updates. Every 50 updates, evaluate negative log likelihood on known-author validation poems, weighting authors equally, poems equally within author, and sampled couplets equally within poem. Save only an improvement greater than 0.002; stop after eight checks without improvement. The initial random classifier is an eligible checkpoint. There is no label smoothing, unknown-author training data, entropy-maximizing objective, or temperature scaling. The nine recorded training loops plus their selection checks took {seconds:.1f} summed seconds, excluding feature extraction, startup, and outer evaluation.

The experiment plan and test samples were saved before training. All nine checkpoint hashes were locked before current-run outer-author evaluation. The same validation data select checkpoints and set rejection thresholds; this is not independent calibration. Test authors have also been inspected in earlier experiments, so the findings remain exploratory.

| Excluded author | Seed | Selected/completed updates | Train-probe accuracy | Validation accuracy | Known test accuracy | Novelty AUC |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(seedrows)}

## Per-author accuracy and sample sizes

The classifier sees all four known labels at inference. Below, each author's couplets are weighted equally by poem. Accuracy is not solely due to separating elegy from hexameter, though genre can still contribute strongly.

| Excluded author | Known test author | Couplets correctly classified |
|---|---|---:|
{chr(10).join(classrows)}

| Excluded author | Known test poems, all genres | Known reference love elegies | Excluded love elegies |
|---|---:|---:|---:|
{chr(10).join(counts)}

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
'''
    (P/'README.md').write_text(body)
    html=markdown.markdown(body,extensions=['tables','fenced_code'])
    (P/'report.html').write_text('''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>LatinBERT author classification</title><style>body{font:17px/1.6 system-ui,sans-serif;max-width:1100px;margin:40px auto;padding:0 24px;color:#25333c;background:#fafbf9}h1{font-size:34px;line-height:1.2}h2{margin-top:40px}a{color:#087e86}img{width:100%;height:auto}table{border-collapse:collapse;width:100%;font-size:14px;display:block;overflow:auto}th,td{padding:10px 12px;border-bottom:1px solid #dce3e1;text-align:left}th{background:#eaf0ed}pre{overflow:auto;padding:20px;background:#edf1ee}code{font-size:.9em}p{max-width:980px}</style></head><body>'''+html+'</body></html>')
    archive=P.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(P.rglob('*')):
            if f.is_file() and '__pycache__' not in f.parts:z.write(f,Path(P.name)/f.relative_to(P))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print(conclusion);print('ZIP MB',archive.stat().st_size/1e6)
if __name__=='__main__':main()
