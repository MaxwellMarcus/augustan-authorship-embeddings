"""Summarize saved averaging experiments. No training or new encoding."""
from pathlib import Path
import base64,hashlib,html,json,zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
P=Path(__file__).resolve().parent;O=P.parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})
BLUE='#2766a5';ORANGE='#cf692c';TEAL='#218478';PURPLE='#8654a3';GRAY='#697888'
files={};figures=[]
def read(folder,file='results.json'):
 p=O/folder/file;files[str(p.relative_to(O))]=hashlib.sha256(p.read_bytes()).hexdigest()
 return json.loads(p.read_text())
def rows(folder,file):
 p=O/folder/file;files[str(p.relative_to(O))]=hashlib.sha256(p.read_bytes()).hexdigest()
 return [json.loads(l) for l in p.read_text().splitlines()]
def vectors(folder,file):
 p=O/folder/file;files[str(p.relative_to(O))]=hashlib.sha256(p.read_bytes()).hexdigest();return np.load(p)
def unit(x):
 x=np.asarray(x,dtype=float);return x/np.linalg.norm(x)
def center(v):return unit(np.asarray(v,dtype=float).mean(0))
def means(rr,v):
 return [center(v),center([center(v[[i for i,r in enumerate(rr) if r['cv_group']==g]]) for g in dict.fromkeys(r['cv_group'] for r in rr)])]
def save(fig,slug,title,caption,data):
 fig.suptitle(title,fontsize=18,x=.02,ha='left')
 fig.tight_layout(rect=[0,0,1,.95],pad=1.5)
 for ext in ['png','svg']:fig.savefig(P/'figures'/f'{slug}.{ext}',dpi=165,bbox_inches='tight')
 plt.close(fig);(P/'data'/f'{slug}.json').write_text(json.dumps(data,indent=2,ensure_ascii=False))
 figures.append(dict(slug=slug,title=title,caption=caption))
def axis(ax):
 ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True);ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f'));ax.set_xlabel('Cosine similarity · expanded scale')
base=read('sulpicia-group-averages');anon=read('anonymous-elegy-comparison');gender=read('sulpicia-masculine-speaker');short=read('sulpicia-short-propertius');syn=read('sulpicia-synthetic-short-poems')
br=rows('sulpicia-group-averages','inputs.jsonl');bv=vectors('sulpicia-group-averages','embeddings.npz');assert list(bv['ids'])==[r['id'] for r in br]
group={};counts={}
for g,ids in base['groups'].items():
 ix=[i for i,r in enumerate(br) if r['cv_group'] in ids];group[g]=means([br[i] for i in ix],bv['embeddings'][ix]);counts[g]={'poems':len(ids),'couplets':len(ix)}
for g in ['Short Propertius','Remaining Propertius']:
 ids=short['groups'][g];ix=[i for i,r in enumerate(br) if r['cv_group'] in ids];group[g]=means([br[i] for i in ix],bv['embeddings'][ix]);counts[g]={'poems':len(ids),'couplets':len(ix)}
az=vectors('anonymous-elegy-comparison','centroids.npz')
for g in anon['groups']:
 i=anon['labels'].index(g);group[g]=[az['centroids'][i],az['equal_poem_centroids'][i]];counts[g]=anon['counts'][g]
i=anon['labels'].index('Sulpicia (gender-swapped)');group['Gender-edited Sulpicia']=[az['centroids'][i],az['equal_poem_centroids'][i]];counts['Gender-edited Sulpicia']={'poems':6,'couplets':20}
sr=rows('sulpicia-synthetic-short-poems','inputs.jsonl');sv=vectors('sulpicia-synthetic-short-poems','embeddings.npz');assert list(sv['ids'])==[r['id'] for r in sr]
group['Synthetic poems']=means(sr[1::2],sv['embeddings'][1::2]);counts['Synthetic poems']={'poems':6,'couplets':20}
labels=['Sulpicia','Gender-edited Sulpicia','Garland','Tibullus','Propertius','Ovid','Short Propertius','Catalepton','Catalepton (4–10 lines)','Priapea','Priapea (4–10 lines)','Inscriptions','Synthetic poems']
C=np.stack([group[g][0] for g in labels]);M=C@C.T
np.savez_compressed(P/'data'/'averages.npz',labels=np.array(list(group)),equal_couplet=np.stack([v[0] for v in group.values()]),equal_poem=np.stack([v[1] for v in group.values()]))
# 1. Pairwise collection overview.
fig,ax=plt.subplots(figsize=(13.8,12))
names=[x.replace('Gender-edited Sulpicia','Gender-edited\nSulpicia').replace(' (4–10 lines)','\n4–10 lines').replace('Short Propertius','Short\nPropertius').replace('Synthetic poems','Synthetic\npoems') for x in labels]
im=ax.imshow(M,cmap='YlGnBu',vmin=.92,vmax=1)
ax.set_xticks(range(len(labels)),names,rotation=50,ha='right',fontsize=9);ax.set_yticks(range(len(labels)),names,fontsize=10)
for i in range(len(labels)):
 for j in range(len(labels)):ax.text(j,i,f'{M[i,j]:.3f}',ha='center',va='center',fontsize=8,color='white' if M[i,j]>.973 else '#183246')
fig.colorbar(im,ax=ax,shrink=.7,label='Cosine similarity; color scale 0.92–1.00')
save(fig,'01-overview','All collection averages, together','Equal weight per couplet. Some groups overlap: short subsets belong to their parent collections, and edited Sulpicia derives from the original. Near-one cosines are not authorship probabilities. “Priapea” means the elegiac Corpus Priapeorum selection.',{'labels':labels,'cosine':M.tolist()})
# 2. Weighting and Sulpicia/Garland side by side.
refs=['Tibullus','Propertius','Ovid','Short Propertius','Catalepton','Catalepton (4–10 lines)','Priapea','Priapea (4–10 lines)','Inscriptions','Synthetic poems'];data=[]
fig,axs=plt.subplots(1,2,figsize=(13,6.8),sharey=True)
for k,ax in enumerate(axs):
 for j,g in enumerate(refs):
  a=float(group['Sulpicia'][k]@group[g][k]);b=float(group['Garland'][k]@group[g][k]);ax.plot([a,b],[j,j],color='#c4cbd3',lw=1);ax.plot(a,j,'o',color=BLUE,label='Sulpicia' if j==0 else None);ax.plot(b,j,'D',color=TEAL,label='Garland' if j==0 else None);data.append({'weighting':['couplet','poem'][k],'reference':g,'Sulpicia':a,'Garland':b})
 ax.set_title(['Equal weight per couplet','Equal weight per poem'][k]);axis(ax);ax.legend(loc='upper left');ax.set_xlim(.92,1)
axs[0].set_yticks(range(len(refs)),refs);axs[0].invert_yaxis()
save(fig,'02-target-comparisons','How close are the references to Sulpicia and the Garland?','The Garland is generally closer to the large elegist averages. Catalepton versus Priapea changes order when poems receive equal weight. Equal-poem averaging normalizes each poem mean before averaging; it is a sensitivity check, not an additional independent test.',data)
# 3. Amount of text.
fig,ax=plt.subplots(figsize=(11,6.8));data=[]
for j,g in enumerate(labels):
 n=counts[g]['couplets'];ax.barh(j,n,color=ORANGE if g=='Synthetic poems' else BLUE,alpha=.85);ax.text(n*1.08,j,f"{n:,} couplets · {counts[g]['poems']} poems/sections",va='center',fontsize=9);data.append({'group':g,**counts[g]})
ax.set_yticks(range(len(labels)),labels);ax.invert_yaxis();ax.set_xscale('log');ax.set_xlim(1,24000);ax.set_xlabel('Usable couplets · logarithmic axis');ax.grid(axis='x',alpha=.15)
save(fig,'03-sample-sizes','The collection averages contain very different amounts of text','These are the usable texts already in our data, not claims of exhaustive ancient survival. Ovid includes six eligible elegiac works. Subsets and gender edits are overlapping controls; they must not be added together as independent data.',data)
# 4. Short and synthetic controls.
control=['Tibullus','Propertius','Remaining Propertius','Short Propertius','Catalepton','Catalepton (4–10 lines)','Priapea','Priapea (4–10 lines)','Synthetic poems']
fig,axs=plt.subplots(1,2,figsize=(13,6),gridspec_kw={'width_ratios':[1.7,1]});data=[]
for j,g in enumerate(control):
 x=[float(group['Sulpicia'][k]@group[g][k]) for k in range(2)];axs[0].plot(x,[j,j],color='#c4cbd3');axs[0].plot(x[0],j,'o',color=BLUE,label='Equal couplets' if j==0 else None);axs[0].plot(x[1],j,'D',color=ORANGE,label='Equal poems' if j==0 else None);data.append({'reference':g,'couplet':x[0],'poem':x[1],**counts[g]})
axs[0].set_yticks(range(len(control)),[f"{g}  ({counts[g]['couplets']*2} lines)" for g in control]);axs[0].invert_yaxis();axis(axs[0]);axs[0].set_xlim(.92,.986);axs[0].legend(loc='upper left');axs[0].set_title('Similarity to Sulpicia')
rr=syn['regrouping_control'];xx=np.arange(2)
for mode,color in [('equal_couplet',BLUE),('equal_poem',ORANGE)]:
 ys=[rr[mode]['sulpicia_vs_six_poems'],rr[mode]['sulpicia_vs_one_long_poem']];axs[1].plot(xx,ys,'o-',color=color,label=mode.replace('_',' '))
axs[1].set_xticks(xx,['Six short\npoems','Same lines as\none long poem']);axs[1].set_ylabel('Similarity to Sulpicia');axs[1].set_ylim(.922,.929);axs[1].yaxis.set_major_formatter(FormatStrFormatter('%.3f'));axs[1].set_title('Regrouping synthetic lines');axs[1].grid(axis='y',alpha=.2)
save(fig,'04-length-controls','Does matching short-poem length reproduce the pattern?','Short Catalepton: six poems / 38 lines, versus Sulpicia’s six / 40. Short Propertius: I.21, I.22, II.11, totaling 26 lines. Synthetic poems match 10, 8, 4, 6, 6, 6 lines with approximate elegiac metre. The encoder sees individual couplets: relabeling the same lines does not change the equal-couplet average. Short-form language, topic and small-sample variability remain uncontrolled.',{'comparisons':data,'regrouping':rr})
# 5. Gender intervention, matched rerun results.
fig,axs=plt.subplots(1,2,figsize=(12,5),gridspec_kw={'width_ratios':[1.4,1]});data=[]
for j,(g,x) in enumerate(gender['metrics']['equal_couplet']['comparisons'].items()):
 axs[0].plot([x['original'],x['masculine']],[j,j],color='#9aa8b6',lw=2);axs[0].plot(x['original'],j,'o',color=BLUE,label='Original' if j==0 else None);axs[0].plot(x['masculine'],j,'D',color=ORANGE,label='Edited' if j==0 else None);axs[0].text(min(x['original'],x['masculine'])-.0002,j+.22,f"Δ {x['change']:+.4f}",fontsize=9);data.append({'reference':g,**x})
axs[0].set_yticks(range(len(data)),[x['reference'] for x in data]);axs[0].invert_yaxis();axis(axs[0]);axs[0].legend(loc='lower right');axs[0].set_xlim(.970,.984);axs[0].set_title('Similarity to reference averages')
pp=list(gender['per_poem']);yy=[1-gender['per_poem'][p]['original_vs_masculine'] for p in pp];axs[1].barh(range(6),yy,color=ORANGE);axs[1].set_yticks(range(6),[f'III.{n}' for n in range(13,19)]);axs[1].invert_yaxis();axs[1].set_xlabel('1 − cosine(original poem, edited poem)');axs[1].set_title('Change within each poem');axs[1].grid(axis='x',alpha=.2)
save(fig,'05-gender-edits','Changing the speaker, lover and rival’s grammatical gender','18 substitutions across 13 of 20 couplets. The aggregate original–edited cosine is 0.99908. Similarities to these five ancient references all decrease slightly. This changes explicit gendered wording; it does not remove a broader female perspective. Left panel uses the matched original rerun to control numerical variation.',{'comparisons':data,'per_poem':gender['per_poem'],'metrics':gender['metrics']})
# 6. All editorial/collection sensitivity variants.
gg=['Catalepton','Catalepton (without epilogue)','Catalepton (4–10 lines)','Priapea','Priapea (without III)','Priapea (4–10 lines)','Inscriptions','Inscriptions (less edited)']
fig,axs=plt.subplots(1,2,figsize=(12.5,5.8),sharey=True);data=[]
for k,ax in enumerate(axs):
 for j,g in enumerate(gg):
  a=float(group[g][k]@group['Sulpicia'][k]);b=float(group[g][k]@group['Gender-edited Sulpicia'][k]);ax.plot([a,b],[j,j],color='#b4bdc5');ax.plot(a,j,'o',color=BLUE,label='Original Sulpicia' if j==0 else None);ax.plot(b,j,'D',color=ORANGE,label='Gender-edited' if j==0 else None);data.append({'weighting':['couplet','poem'][k],'reference':g,'original':a,'edited':b})
 axis(ax);ax.set_title(['Equal couplet weights','Equal poem weights'][k]);ax.legend(loc='lower right');ax.set_xlim(.935,.985)
axs[0].set_yticks(range(len(gg)),gg);axs[0].invert_yaxis()
save(fig,'06-anonymous-sensitivity','Anonymous collections: length and editorial checks','Catalepton uses nine elegiac poems, with one corrupt couplet excluded; the epilogue is source 14a / modern 15. Priapea uses 34 elegiac poems; one check omits III. The inscription pilot has six couplets; the less-edited subset has only three. Subset changes also change sample size, so differences do not isolate editorial effects.',data)
# 7. Ovid collection composition.
ov=base['ovid_sensitivity'];ww=list(ov['similarities_by_work'])+['All eligible works','Equal weight per work'];fig,ax=plt.subplots(figsize=(10.5,5.8));data=[]
for j,w in enumerate(ww):
 d=ov['similarities_by_work'].get(w,ov['equal_work_centroid'] if w=='Equal weight per work' else {g:float(group[g][0]@group['Ovid'][0]) for g in ['Sulpicia','Garland']})
 for g,color,marker in [('Sulpicia',BLUE,'o'),('Garland',TEAL,'D')]:ax.plot(d[g],j,marker,color=color,label=g if j==0 else None)
 ax.plot([d['Sulpicia'],d['Garland']],[j,j],color='#c4cbd3',zorder=0);data.append({'work':w,**d})
ax.set_yticks(range(len(ww)),[w+(f" ({ov['work_counts'][w]['couplets']} couplets)" if w in ov['work_counts'] else '') for w in ww]);ax.invert_yaxis();axis(ax);ax.legend(loc='lower left')
save(fig,'07-ovid-works','The Ovid average depends on which works contribute','All eligible Ovidian elegy already in the dataset: Amores, Heroides, Medicamina, Ars Amatoria, Remedia Amoris and Ibis. Large works dominate equal-couplet weighting. The final row instead gives each normalized work mean equal weight. Work, topic, register and sample size change together.',data)
# 8. Leave-one-out and resampling context.
fig,axs=plt.subplots(1,2,figsize=(13,5.7),gridspec_kw={'width_ratios':[1,1.3]});data=[]
ref=['Tibullus','Propertius','Ovid']
for j,g in enumerate(ref):
 for target,offset,color in [('Sulpicia',-.12,BLUE),('Garland',.12,TEAL)]:
  vals=[x['similarity'][g] for x in base['leave_one_out'] if x['group']==target];full=float(group[target][0]@group[g][0]);axs[0].plot([min(vals),max(vals)],[j+offset]*2,color=color,lw=2);axs[0].scatter(vals,[j+offset]*len(vals),s=17,color=color,alpha=.6);axs[0].plot(full,j+offset,'D',color=color,label=target if j==0 else None);data.append({'target':target,'reference':g,'full':full,'leave_one_out':vals})
axs[0].set_yticks(range(3),ref);axs[0].invert_yaxis();axis(axs[0]);axs[0].legend(loc='lower left');axs[0].set_title('Remove one target poem at a time')
qq=base['matched_pair_quantiles'];observed=base['matched_context']['observed_sulpicia_garland']
for j,(pair,v) in enumerate(qq.items()):
 a,b=pair.split(' | ');color=TEAL if a==b else GRAY;axs[1].plot([v[0],v[2]],[j,j],color=color,lw=2);axs[1].plot(v[1],j,'o',color=color)
axs[1].axvline(observed,color=ORANGE,lw=2,label='Observed Sulpicia–Garland');axs[1].set_yticks(range(len(qq)),[p.replace(' | ',' / ') for p in qq],fontsize=9);axs[1].invert_yaxis();axis(axs[1]);axs[1].legend(loc='lower left',fontsize=9);axs[1].set_title('Matched-size reference draws')
save(fig,'08-robustness','How much do the averages depend on the sample?','Left: each small dot removes one target poem; diamonds use all poems. Ranges are sensitivity ranges, not confidence intervals. Right: median and 2.5–97.5% empirical quantiles from 1,000 draws per ordered author pairing, matching the 20- and 57-couplet profiles. Green means the same known author. These are excerpts from longer poems, not complete short-poem controls; the orange line is not a significance test.',{'leave_one_out':data,'matched_quantiles':qq,'matched_context':base['matched_context']})
# Validation: all main reused comparisons agree with previous outputs.
checks={}
for source,rr,mat in [('original',base,base['cosine']),('anonymous',anon,anon['cosine'])]:
 errs=[]
 for i,a in enumerate(rr['labels']):
  aa='Gender-edited Sulpicia' if a=='Sulpicia (gender-swapped)' else a
  for j,b in enumerate(rr['labels']):
   bb='Gender-edited Sulpicia' if b=='Sulpicia (gender-swapped)' else b
   errs.append(abs(float(group[aa][0]@group[bb][0])-mat[i][j]))
 checks[source+'_max_difference']=max(errs);assert max(errs)<2e-6
assert np.isfinite(M).all() and np.allclose(M,M.T) and np.allclose(np.diag(M),1)
checks['all_passed']=True;checks['graphs']=len(figures)
(P/'validation.json').write_text(json.dumps(checks,indent=2))
(P/'manifest.json').write_text(json.dumps({'source_sha256':files,'method':'Existing frozen LatinBERT embeddings only; float64 means; no new encoding or training. Tiny archived precision differences < 2e-6 are checked.','script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2))
# Offline, portable figure gallery.
intro='''<header><p class="eyebrow">TIBULLUS III · AVERAGING EXPERIMENTS</p><h1>Sulpicia in comparison</h1><p class="lede">Eight graphs bringing together the group averages, poem-length controls, gender edits, synthetic poems, and anonymous collections.</p><div class="note"><b>How to read these graphs.</b> Higher cosine means more similar frozen LatinBERT averages. It is not a probability of shared authorship. Averaging does not remove topic, and a collection average can conceal multiple authors. Expanded axes make small differences visible.</div><p>Sulpicia = III.13–18 (six poems, 40 lines). Garland = III.8–12 (five poems, 114 lines). Primary averages give every normalized couplet equal weight. The sensitivity version gives every normalized poem mean equal weight.</p></header>'''
nav='<nav>'+''.join(f'<a href="#{f["slug"]}">{i+1:02d} {html.escape(f["title"])}</a>' for i,f in enumerate(figures))+'</nav>'
sections=[]
for i,f in enumerate(figures):
 img=base64.b64encode((P/'figures'/f'{f["slug"]}.png').read_bytes()).decode()
 sections.append(f'<section id="{f["slug"]}"><h2>{i+1:02d} · {html.escape(f["title"])}</h2><p>{html.escape(f["caption"])}</p><img src="data:image/png;base64,{img}" alt="{html.escape(f["title"])}"><p class="links"><a href="figures/{f["slug"]}.png">PNG</a> · <a href="figures/{f["slug"]}.svg">SVG</a> · <a href="data/{f["slug"]}.json">Exact plotted data</a> · <a href="#top">Back to contents</a></p></section>')
source_links=['sulpicia-group-averages','sulpicia-short-propertius','sulpicia-masculine-speaker','sulpicia-synthetic-short-poems','anonymous-elegy-comparison']
footer='<footer><h2>Source experiments and reproducibility</h2><p>This report summarizes the averaging experiments only. It does not combine these comparisons into an authorship score. The synthetic corpus contains AI-generated Latin on unrelated everyday topics and only approximate elegiac metre. The full datasets, exclusions and original experiment reports remain unchanged.</p><ul>'+''.join(f'<li><a href="../{g}/'+('report.html' if (O/g/'report.html').exists() else 'README.md')+f'">{g}</a></li>' for g in source_links)+'</ul><p><a href="data/averages.npz">Collection vectors</a> · <a href="manifest.json">Source hashes</a> · <a href="validation.json">Validation</a> · <a href="build.py">Rebuild script</a></p></footer>'
css='''*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#f3f5f6;color:#213142;font:16px/1.6 system-ui,sans-serif}main{max-width:1200px;margin:auto;padding:42px 26px}header{padding:24px 0}h1{font-size:48px;letter-spacing:-1.5px;line-height:1.1;margin:12px 0 20px}h2{font-size:25px;line-height:1.3}.eyebrow{letter-spacing:2px;font-size:12px;font-weight:750;color:#2766a5}.lede{font-size:21px;max-width:880px}.note{background:#e4edf4;padding:18px 22px;border-left:4px solid #2766a5;margin:24px 0}nav{display:grid;grid-template-columns:1fr 1fr;gap:8px 28px;padding:22px 0 40px}a{color:#225e94;text-underline-offset:3px}section{background:white;border:1px solid #dce3e8;border-radius:12px;padding:26px;margin:0 0 28px;scroll-margin-top:20px}section p{max-width:1000px;color:#4b5b69}img{display:block;width:100%;height:auto}.links{font-size:14px}footer{padding:24px 0;color:#4b5b69}@media(max-width:650px){main{padding:20px 12px}section{padding:16px}h1{font-size:36px}nav{grid-template-columns:1fr}}@media print{nav,.links{display:none}section{break-inside:avoid;border:0;padding:0}body{background:white}}'''
(P/'report.html').write_text('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Sulpicia — averaging experiments</title><style>'+css+'</style></head><body id="top"><main>'+intro+nav+''.join(sections)+footer+'</main></body></html>')
(P/'README.md').write_text('# Sulpicia averaging summary\n\nOpen report.html. Eight graphs are embedded for offline viewing; PNG, SVG and exact numerical data are also provided. Source reports stay in their original sibling directories. No new model training or encoding. Rebuild from the original workspace using work/venv/bin/python outputs/sulpicia-averaging-summary/build.py.\n')
with zipfile.ZipFile(O/'sulpicia-averaging-summary.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in P.rglob('*'):
  if p.is_file():z.write(p,p.relative_to(O))
print(json.dumps(checks,indent=2));print(P/'report.html')
