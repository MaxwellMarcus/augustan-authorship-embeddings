from pathlib import Path
import os,json,zipfile,shutil
os.environ['MPLCONFIGDIR']='work/mpl'
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import markdown
P=Path('outputs/latinbert-topic-transfer');W=Path('work/latinbert-topic-transfer')
def read(f):return json.loads((P/f).read_text())
plan=read('experiment_plan.json');results=read('test_results.json');summary=results['summary'];macro=results['macro'];folds=plan['folds'];seeds=plan['seeds'];methods=plan['samplers']
manifest={n:read(f'runs/{n}/manifest.json') for n in results['runs']}
audit={n:read(f'runs/{n}/sampling_audit.json')['means'] for n in manifest}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
colors={'base':'#647480','control':'#177d91','topic_controlled':'#bc6630'}
fig,axes=plt.subplots(1,3,figsize=(12,4.2),layout='constrained')
for ax,h in zip(axes,folds):
 s=summary[h];values=[s['base_auc'],s['control']['mean'],s['topic_controlled']['mean']]
 ax.bar([0,1,2],values,color=[colors[k] for k in ['base','control','topic_controlled']],alpha=.7,width=.6)
 for j,m in enumerate(methods,1):ax.scatter(np.array([-0.12,0,.12])+j,s[m]['seed_scores'],s=32,color=colors[m],edgecolor='white',zorder=3)
 ax.axhline(.5,c='#aaa',ls='--',lw=1);ax.set(xticks=[0,1,2],xticklabels=['Base','Control','Topic'],ylim=(0,1),title=f'{h} excluded',ylabel='Author verification AUC')
fig.suptitle('Held-out-author performance · dots are three training seeds',fontsize=15)
fig.savefig(P/'author_transfer.png',dpi=180);plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(12,4.2),layout='constrained')
lengthrows=[]
for ax,h in zip(axes,folds):
 base=[results['base'][h]['matched_length'][str(k)]['auc'] for k in [1,2,3]]
 ax.plot([2,4,6],base,'o-',label='Base',color=colors['base'])
 curves={}
 for m in methods:
  scores=np.array([[results['runs'][f'{h.lower()}_{m}_{s}']['matched_length'][str(k)]['auc'] for k in [1,2,3]] for s in seeds])
  means=scores.mean(0);curves[m]=means
  ax.plot([2,4,6],means,'o-',label='Control' if m=='control' else 'Topic',color=colors[m])
  ax.fill_between([2,4,6],scores.min(0),scores.max(0),alpha=.12,color=colors[m])
 for i,k in enumerate([1,2,3]):lengthrows.append(f'| {h} | {2*k} | {base[i]:.3f} | {curves["control"][i]:.3f} | {curves["topic_controlled"][i]:.3f} |')
 ax.set(title=f'{h} excluded',xlabel='Lines of text',ylabel='Author verification AUC',xticks=[2,4,6],ylim=(0,1));ax.axhline(.5,c='#aaa',ls='--',lw=1)
axes[0].legend(frameon=False)
fig.suptitle('More text, same passage starts and poem set · shading is seed range',fontsize=15)
fig.savefig(P/'passage_length.png',dpi=180);plt.close(fig)
foldrows=[];seedrows=[];auditrows=[]
for h in folds:
 s=summary[h];delta=s['topic_controlled']['mean']-s['control']['mean']
 foldrows.append(f'| {h} | {s["base_auc"]:.3f} | {s["control"]["mean"]:.3f} | {s["topic_controlled"]["mean"]:.3f} | {delta:+.3f} |')
 for i,seed in enumerate(seeds):seedrows.append(f'| {h} | {seed} | {s["control"]["seed_scores"][i]:.3f} | {s["topic_controlled"]["seed_scores"][i]:.3f} | {s["paired_deltas"][i]:+.3f} |')
 for m in methods:
  keys=['elegiac:positive_content_cosine','elegiac:matched_negative_content_cosine','elegiac:negative_content_cosine','elegiac:positive_cross_work_fraction','elegiac:negative_wordcount_difference']
  vals=[np.mean([audit[f'{h.lower()}_{m}_{s}'][k] for s in seeds]) for k in keys]
  auditrows.append(f'| {h} | {m} | '+' | '.join(f'{v:.3f}' for v in vals)+' |')
development_rows=[]
for h in folds:
 for m in methods:
  histories=[read(f'runs/{h.lower()}_{m}_{seed}/development_history.json') for seed in seeds]
  base_train=np.mean([v[0]['training']['auc'] for v in histories]);base_dev=np.mean([v[0]['validation']['auc'] for v in histories])
  end_train=np.mean([v[-1]['training']['auc'] for v in histories]);end_dev=np.mean([v[-1]['validation']['auc'] for v in histories])
  development_rows.append(f'| {h} | {m} | {base_train:.3f} | {end_train:.3f} | {base_dev:.3f} | {end_dev:.3f} |')
positive=sum(summary[h]['topic_controlled']['mean']>summary[h]['control']['mean'] for h in folds)
beatbase=sum(summary[h]['topic_controlled']['mean']>summary[h]['base_auc'] for h in folds)
paired_positive=sum(d>0 for h in folds for d in summary[h]['paired_deltas'])
if positive==3 and beatbase==3:
 conclusion='The topic-controlled recipe gives a small mean improvement in all three excluded-author folds on the primary single-couplet sample. Scores remain close to chance, and the advantage over control does not persist at six lines. This is limited exploratory evidence, not a reliable attribution method.'
else:
 conclusion=f'The topic-controlled recipe improves the mean score in {positive} of 3 author folds and beats untouched LatinBERT in {beatbase} of 3. It does not meet the proposed requirement of a consistent improvement across authors over both controls.'
length_gains={m:np.mean([np.mean([results['runs'][f'{h.lower()}_{m}_{s}']['matched_length']['3']['auc']-results['runs'][f'{h.lower()}_{m}_{s}']['matched_length']['1']['auc'] for s in seeds]) for h in folds]) for m in methods}
length_macro={k:{'base':float(np.mean([results['base'][h]['matched_length'][k]['auc'] for h in folds])),**{m:float(np.mean([results['runs'][f'{h.lower()}_{m}_{seed}']['matched_length'][k]['auc'] for h in folds for seed in seeds])) for m in methods}} for k in ['1','2','3']}
seconds=sum(m['training_seconds'] for m in manifest.values());memory=max(m['peak_observed_mps_driver_GB'] for m in manifest.values())
counts=read('test_design.json');countrows=[]
for h,d in counts.items():countrows.append(f'| {h} | {d["counts"]["primary_poems_by_author"][h]} | {d["counts"]["primary_blocks"]} | {d["counts"]["length_poems_by_author"][h]} |')
body=f'''# LatinBERT: does controlling content improve author transfer?

**{conclusion}**

Across the three authors, mean single-couplet AUC is **{macro['base_auc']:.3f}** for untouched LatinBERT, **{macro['control']['mean']:.3f}** for the control sampler, and **{macro['topic_controlled']['mean']:.3f}** for the topic-controlled sampler. The paired macro change is **{macro['paired_delta']:+.3f}**; {paired_positive} of 9 author/seed comparisons favor the topic recipe.

On the separate matched-length sample, six-line AUC is **{length_macro['3']['topic_controlled']:.3f}** for topic-controlled and **{length_macro['3']['control']:.3f}** for control: essentially tied. Aggregating more text helps both recipes more than changing the sampler helps the primary single-couplet score.

All 18 runs completed the fixed 900 updates. No excluded-author result selected a checkpoint. Each recipe uses one encoder and cosine similarity; the reported means summarize repeated experiments and are not an inference ensemble. No Book III attribution was attempted.

![Held-out-author results](author_transfer.png)

## Primary results

AUC measures whether passages from different poems by the excluded author rank above different-author passages of the same meter and similar length. Chance is 0.5. AUC is not a probability that a historical author wrote a poem.

| Excluded author | Untouched base | Control, mean of 3 seeds | Topic-controlled, mean of 3 seeds | Topic minus control |
|---|---:|---:|---:|---:|
{chr(10).join(foldrows)}
| Equal-author macro | {macro['base_auc']:.3f} | {macro['control']['mean']:.3f} | {macro['topic_controlled']['mean']:.3f} | {macro['paired_delta']:+.3f} |

The reference poems come only from the known-author test partition. Ovid's evaluation is restricted to *Amores* to keep the main test in love elegy. All securely eligible Ovidian works in the training partition remain available to training when Ovid is not the excluded author. Each fold excludes its named author from training and development; Propertius is allowed in training for the Ovid and Tibullus folds. This is not a final untouched Propertius test.

| Excluded author | Eligible anchor poems in primary sample | Primary blocks, including references | Anchor poems in matched-length sample |
|---|---:|---:|---:|
{chr(10).join(countrows)}

Within each query, candidate poems receive equal total weight within the same-author and different-author labels. Query scores are averaged within anchor poem, then equally across anchor poems. Different-author reference counts are unequal across the two reference authors; the full results therefore also report each reference author separately. The macro score weights the three excluded authors equally.

## Does more text help?

![Matched passage-length results](passage_length.png)

Every input remains two lines. For four- and six-line comparisons, normalize the mean of two or three couplet embeddings from the same contiguous passage. This uses one model and one cosine-similarity rule. The same starts, poem set, and sample counts are used across lengths; four and two lines are prefixes of the six-line blocks. Reference length matching allows at most two words per couplet. Six-line blocks do not overlap.

On this matched set, the six-line minus two-line AUC change, averaged equally over authors and seeds, is **{length_gains['control']:+.3f}** for control and **{length_gains['topic_controlled']:+.3f}** for topic-controlled training. At six lines, the macro AUC is {length_macro['3']['base']:.3f} for the base, {length_macro['3']['control']:.3f} for control, and {length_macro['3']['topic_controlled']:.3f} for topic-controlled training. These are conditional comparisons among poems with six consecutive eligible lines. They do not establish accuracy for poems that survive in only two or four lines, or a universally optimal passage length.

| Excluded author | Lines | Base | Control | Topic-controlled |
|---|---:|---:|---:|---:|
{chr(10).join(lengthrows)}

## What was held constant

Both recipes start from untouched `latincy/latin-bert`. Each has 393,216 trainable LoRA parameters: rank 16, alpha 32, query/value projections in layers 4–11, dropout 0.15. Base weights are frozen in float16 on MPS; adapters and AdamW state use float32. There is no integer quantization. Both use learning rate 0.0001, weight decay 0.05, 100 warmup updates, and the preceding intermediate experiment's cosine schedule with horizon 2,400. This is an equal-budget comparison, not a comparison of each recipe after separate optimization of its training duration. Training ends at update 900 for every run; development is recorded at 0, 300, 600, 900 for diagnosis only.

Each update has two microbatches of 24 couplets, one elegiac and one hexameter. Each contains two authors and four distinct poems per author, with three couplets per poem. Authors are balanced within meter. Both recipes use the same supervised contrastive loss (temperature 0.1), exclude same-poem comparisons, mask 25% of non-function words, and preferentially match couplet lengths within two words. A shortage of length-matched passages triggers the same documented fallback. Paired seeds have identical initial adapter weights; sample texts differ, so exact dropout random-number consumption is not guaranteed to remain identical.

The 18 completed runs used {seconds/60:.1f} summed training minutes, including their diagnostic development evaluations. Maximum observed MPS driver memory per run was {memory:.2f} GB, not total system memory. Each run presented 43,200 couplets; author and poem repetition remain limitations of this small corpus.

## What changed in the sampler

The control samples poems and couplets randomly under the author, meter, and length constraints. The topic-controlled sampler alternates which author supplies four seed poems. It favors content-dissimilar seed poems and couplets, preferring distinct works when available, and matches a distinct poem and three similar couplets from the other author to each seed. This creates hard different-author comparisons within each matched slot. The loss still includes all eligible cross-author comparisons, not only the matched ones.

Content similarity is a **proxy**, derived from the untouched LatinBERT model by pooling non-function-word states. Vectors are centered using only each fold's training passages and normalized. No held-out-author texts fit the centering or enter the sampler. The content encoder is used only to choose training examples; inference still requires just the one adapted encoder. Contextual states can still encode style, diction, genre, and meter; we cannot claim to have isolated topic perfectly. This experiment tests a practical sampling intervention, not a proven separation of content and authorship.

A preflight audit found that the first sampler increased both same-author and different-author similarity. It was revised before any topic training or outer-author scoring; one preliminary control run was interrupted and excluded. All 18 reported runs started after the revision. The original plan, amendment, and both preflight audits are retained. The amended sampler is the only topic recipe evaluated on outer authors.

## Did the sampler implement the intended change?

Values below are averages of training-batch audits across seeds. Cosines use the frozen, training-centered content proxy. “Matched negatives” compares the two authors in corresponding sampling slots. “All negatives” includes the other slots too. Cross-work fraction measures same-author positive comparisons from different named works. Word difference averages the absolute couplet word-count difference over all negatives.

| Excluded author | Sampler | Positive content cosine | Matched negative cosine | All negative cosine | Positive cross-work fraction | Negative word difference |
|---|---|---:|---:|---:|---:|---:|
{chr(10).join(auditrows)}

Poem/topic diversity and lexical selection can change which passages are repeated. Those changes are part of the sampling intervention; this does not identify which individual sampling component caused any outcome. Every run records per-passage exposure counts and length fallback counts.

## Learning on familiar authors

These diagnostic probes use up to four couplets per eligible love-elegy poem, fixed before training. They exclude the outer held-out author. Scores average queries within poems and then authors equally; they did not select a checkpoint. A topic recipe that preserves the base score while learning little on the training probe may be underfitting at this fixed budget. Beating a damaged control alone would not demonstrate newly learned transferable style.

| Excluded author | Recipe | Base train probe | Final train probe | Base development | Final development |
|---|---|---:|---:|---:|---:|
{chr(10).join(development_rows)}

## Seed-level results

| Excluded author | Seed | Control | Topic-controlled | Paired change |
|---|---:|---:|---:|---:|
{chr(10).join(seedrows)}

Three seeds measure some optimization variation, not historical uncertainty. The three folds reuse texts in different roles and share reference poems; they are not three independent populations. No confidence interval treating couplets as independent observations is claimed. The fixed primary sample differs from the preceding single-Propertius experiment; compare the three recipes within this report rather than interpreting changes from earlier headline AUCs.

## What this can support

{conclusion} Even a consistent gain would need further checks before disputed-poem attribution: there are only three substantial elegiac authors in this study, only two elegiac training authors per fold, and many stylistic distinctions can track individual works. The score tests an unfamiliar author's coherence against familiar-author references. It does not fully validate separating several unfamiliar authors from one another, nor calibrate a rejection threshold or probability of Sulpicia's authorship. Propertius had already been inspected in earlier experiments. Exclusion is from supervised fine-tuning; original LatinBERT pretraining may have included these authors.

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
'''
(P/'README.md').write_text(body)
css='''body{font:17px/1.6 system-ui,sans-serif;color:#25323c;background:#f2f5f5;margin:0}main{max-width:1100px;margin:28px auto;padding:38px 44px;background:#fff;border-radius:12px}h1{font-size:32px;line-height:1.2}h2{font-size:23px;margin-top:35px}img{max-width:100%;height:auto}table{border-collapse:collapse;width:100%;font-size:14px;display:block;overflow-x:auto;margin:24px 0}th,td{text-align:left;padding:10px 12px;border-bottom:1px solid #dbe4e7}th{background:#edf3f4}a{color:#087888}li{margin:7px 0}code{font-size:.9em}@media(max-width:650px){main{margin:0;padding:20px}h1{font-size:27px}}'''
(P/'report.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>LatinBERT topic-controlled author transfer</title><style>'+css+'</style><main>'+markdown.markdown(body,extensions=['tables'])+'</main></html>')
for name in manifest:
 (P/'runs'/name/'adapter/README.md').write_text(f'# LatinBERT author-transfer research adapter\n\n{name}: fixed update 900. See ../../../README.md for results, data boundaries, and limitations. Not a validated disputed-authorship classifier. Base: latincy/latin-bert (MIT).\n')
shutil.copy2(W/'run_all.py',P/'run_all.py');shutil.copy2(W/'write_report.py',P/'write_report.py')
archive=P.parent/'latinbert-topic-transfer.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
 for f in sorted(P.rglob('*')):
  if f.is_file() and '__pycache__' not in f.parts:z.write(f,f.relative_to(P.parent))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
print(conclusion);print(json.dumps(macro));print('Archive MB',archive.stat().st_size/1e6)
