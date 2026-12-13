from pathlib import Path
import hashlib,html,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent;S=P.parent/'sulpicia-group-averages'
rr=[json.loads(l) for l in (S/'inputs.jsonl').read_text().splitlines()];z=np.load(S/'embeddings.npz');assert list(z['ids'])==[r['id'] for r in rr];v=z['embeddings'].astype(float)
def unit(x):return x/np.linalg.norm(x)
ids=list(dict.fromkeys(r['cv_group'] for r in rr));cent={};counts={}
for g in ids:
 ix=[i for i,r in enumerate(rr) if r['cv_group']==g];cent[g]=unit(v[ix].mean(0));counts[g]=len(ix)
a,b='Tibullus:Elegies:1.4','Target:IX';score=float(cent[a]@cent[b]);tib=[g for g in ids if g.startswith('Tibullus:')];garland=['Target:'+n for n in ['VIII','IX','X','XI','XII']]
def ranking(query,candidates):return sorted([dict(poem=g,cosine=float(cent[query]@cent[g]),couplets=counts[g]) for g in candidates],key=lambda d:-d['cosine'])
left=ranking(b,tib);right=ranking(a,garland)
pairs=[float(cent[g]@cent[h]) for i,g in enumerate(tib) for h in tib[i+1:]]
result={'pair':{'poem_a':a,'poem_b':b,'cosine':score,'couplets_a':counts[a],'couplets_b':counts[b]},'III9_vs_Tibullus_I_II':left,'I4_vs_Garland':right,'Tibullus_I_II_pair_context':{'pairs':len(pairs),'quantiles_025_50_975':np.quantile(pairs,[.025,.5,.975]).tolist(),'caveat':'Descriptive context only: unequal poem lengths, shared poems across pairs, no significance test.'},'method':'Existing frozen LatinBERT unit vectors for each couplet; float64 equal-couplet mean, then unit normalization. No new encoding or training. For a single poem, the equal-poem and equal-couplet collection formulas coincide.','limitations':['Cosine similarity is not an authorship probability.','Topic and author traits are not separated by this averaging method.','I.4 has 84 usable lines and III.9 has 24; lengths are not matched.','Ranking differences are descriptive; no calibrated uncertainty or significance claim.']}
(P/'results.json').write_text(json.dumps(result,indent=2));np.savez_compressed(P/'averages.npz',ids=np.array([a,b]),averages=np.stack([cent[a],cent[b]]))
selected=[r for r in rr if r['cv_group'] in [a,b]];(P/'inputs.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected))
# Validate the single normalized mean against a direct independent computation.
x=np.sum(v[[i for i,r in enumerate(rr) if r['cv_group']==a]],axis=0);y=np.sum(v[[i for i,r in enumerate(rr) if r['cv_group']==b]],axis=0);assert abs(float(x@y/np.linalg.norm(x)/np.linalg.norm(y))-score)<1e-12
assert counts[a]==42 and counts[b]==12
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.right':False,'axes.spines.top':False})
fig,axs=plt.subplots(1,2,figsize=(12,7),gridspec_kw={'width_ratios':[1.2,1]})
roman={'VIII':'8','IX':'9','X':'10','XI':'11','XII':'12'}
for ax,data,highlight,title in zip(axs,[left,right],[a,b],['III.9 compared with Tibullus I–II','I.4 compared with the Garland']):
 for j,d in enumerate(data):
  hot=d['poem']==highlight;c='#ce682e' if hot else '#2866a4';ax.plot(d['cosine'],j,'o',color=c,ms=9 if hot else 6);ax.text(d['cosine']+.00045,j,f"{d['cosine']:.5f}",va='center',fontsize=9,color=c)
 names=[('III.'+roman[d['poem'].split(':')[-1]] if d['poem'].startswith('Target:') else d['poem'].split(':')[-1])+f"  ({2*d['couplets']} lines)" for d in data]
 ax.set_yticks(range(len(data)),names);ax.set_ylim(len(data)-.4,-.6);ax.set_xlim(.958,.990);ax.set_title(title,fontsize=13);ax.set_xlabel('Cosine similarity · expanded scale');ax.grid(axis='x',alpha=.2)
fig.suptitle(f'Tibullus I.4 and III.9: average cosine {score:.5f}',x=.03,ha='left',fontsize=20,fontweight='bold')
fig.text(.03,.025,'Frozen LatinBERT · normalized mean of couplet embeddings · orange marks the requested pair\nUnequal poem lengths; similarity can reflect topic and is not an authorship probability.',fontsize=10,color='#526170')
fig.tight_layout(rect=[0,.09,1,.94])
for ext in ['png','svg']:fig.savefig(P/f'comparison.{ext}',dpi=180,bbox_inches='tight')
plt.close(fig)
paragraph=f'The cosine between the average embeddings is <b>{score:.5f}</b>. I.4 ranks third among the 16 poems of Tibullus I–II in similarity to III.9; I.2 and I.5 are slightly closer. Looking in the other direction, III.9 is third among the five Garland poems in similarity to I.4, after III.10 and III.11. Thus this is a relatively close comparison, but it is not uniquely close in either reference set.'
context=f'The median similarity among the 120 pairs of poems in Tibullus I–II is {np.median(pairs):.5f}. The requested pair is lower than that median. This is descriptive context, not a significance test: the poems have different lengths, and the comparisons share poems.'
text='<h1>Tibullus I.4 versus III.9</h1><p>'+paragraph+'</p><img src="comparison.png" alt="Similarity rankings for the two poems"><h2>What was averaged</h2><p>I.4: 42 couplets, 84 usable lines. III.9: 12 couplets, 24 lines. III.9 is the poem beginning <i>Parce meo iuueni</i>, in the Garland group. I.4 begins <i>Sic umbrosa tibi contingant tecta, Priape</i>. We reused the same frozen embeddings as the collection-average tests: mean the normalized couplet vectors, normalize the poem mean, then take cosine similarity.</p><p>'+context+'</p><h2>Interpretation</h2><p>The result is compatible with thematic resemblance, but this experiment cannot identify how much of the similarity comes from topic versus style. It provides no calibrated evidence for shared authorship.</p><p><a href="results.json">Exact results and rankings</a> · <a href="averages.npz">Average vectors</a> · <a href="inputs.jsonl">Exact source inputs</a> · <a href="comparison.svg">Vector graph</a></p>'
(P/'report.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Tibullus I.4 and III.9</title><style>body{max-width:1100px;margin:40px auto;padding:0 24px;font:17px/1.6 system-ui;color:#213142}img{width:100%}h1{font-size:34px}a{color:#2866a4}</style>'+text+'</html>')
(P/'manifest.json').write_text(json.dumps({'source_inputs_sha256':hashlib.sha256((S/'inputs.jsonl').read_bytes()).hexdigest(),'source_embeddings_sha256':hashlib.sha256((S/'embeddings.npz').read_bytes()).hexdigest(),'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'independent_cosine_check_passed':True,'line_counts_verified':True},indent=2))
print(json.dumps(result['pair'],indent=2))
