"""Exploratory synthetic short-poem control. No author training or post-score revisions."""
from pathlib import Path
import hashlib,html,importlib.util,json,re,unicodedata
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parent
SOURCE=OUT.parent/'sulpicia-group-averages'
TOPICS=['A gust scattering leaves','An old bridge','A stone wall','A cat watching mice','A child skipping stones','A jar of honey']
LENGTHS=[10,8,4,6,6,6]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def normalize(s):
 s=''.join(c for c in unicodedata.normalize('NFKD',s) if not unicodedata.combining(c)).lower().replace('v','u').replace('j','i')
 return ' '.join(re.findall('[a-z]+',s))
def center(x):
 v=np.asarray(x,dtype=np.float64).mean(0);return v/np.linalg.norm(v)
def average(rows,v,mode):
 if mode=='equal_couplet':return center(v)
 return center([center(v[[i for i,r in enumerate(rows) if r['cv_group']==p]]) for p in dict.fromkeys(r['cv_group'] for r in rows)])

def main():
 poems=(OUT/'poems.txt').read_text().strip().split('\n\n')
 assert [len(p.splitlines()) for p in poems]==LENGTHS
 generated=[];poemrecords=[]
 for k,(topic,text) in enumerate(zip(TOPICS,poems),1):
  lines=text.splitlines();poemrecords.append({'id':f'Synthetic:{k}','topic':topic,'lines':lines,'synthetic':True,'meter':'Intended elegiac couplets; approximate, not guaranteed classical verse'})
  for i in range(0,len(lines),2):
   generated.append({'id':f'Synthetic:{k}:{i+1}-{i+2}','cv_group':f'Synthetic:{k}','model_text':'\n'.join(normalize(l) for l in lines[i:i+2]),'text':'\n'.join(lines[i:i+2]),'training_eligible':False,'synthetic':True})
 (OUT/'corpus.json').write_text(json.dumps(poemrecords,ensure_ascii=False,indent=2))
 allrows=[json.loads(l) for l in (SOURCE/'inputs.jsonl').read_text().splitlines()]
 prior=json.loads((SOURCE/'results.json').read_text());cache=np.load(SOURCE/'embeddings.npz')
 assert list(cache['ids'])==[r['id'] for r in allrows]
 six=prior['groups']['Sulpicia'];ix=[i for i,r in enumerate(allrows) if r['cv_group'] in six]
 original=[allrows[i] for i in ix];assert len(original)==len(generated)==20
 paired=[r for pair in zip(original,generated) for r in pair]
 (OUT/'inputs.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in paired))
 spec=importlib.util.spec_from_file_location('encoder',SOURCE/'analyze.py');encoder=importlib.util.module_from_spec(spec);spec.loader.exec_module(encoder)
 # Freeze text hashes before encoding. Subsequent reruns may reuse only identical inputs.
 manifest={'poems_sha256':sha(OUT/'poems.txt'),'inputs_sha256':sha(OUT/'inputs.jsonl'),'reference_vectors_sha256':sha(SOURCE/'embeddings.npz'),'encoder_script_sha256':sha(SOURCE/'analyze.py'),'script_sha256':sha(__file__),'topic_selection':'random.Random(20261119).sample from a 30-topic everyday-topic list; all poems drafted before embedding; no score-based text revision','prior_model_manifest':json.loads((SOURCE/'manifest.json').read_text())}
 if (OUT/'embeddings.npz').exists():
  old=json.loads((OUT/'manifest.json').read_text())
  for key in ['poems_sha256','inputs_sha256','reference_vectors_sha256','encoder_script_sha256']:assert old[key]==manifest[key]
  v=np.load(OUT/'embeddings.npz')['embeddings'];runtime=old['runtime']
 else:
  (OUT/'pre_encoding_manifest.json').write_text(json.dumps(manifest,indent=2))
  v,runtime=encoder.encode(paired)
  np.savez_compressed(OUT/'embeddings.npz',ids=np.array([r['id'] for r in paired]),embeddings=v)
 manifest['runtime']=runtime;(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
 vo,vg=v[::2].astype('float64'),v[1::2].astype('float64')
 refs={g:prior['groups'][g] for g in ['Garland','Tibullus','Propertius','Ovid']}
 refs['Short Propertius']=['Propertius:Elegies:1.21','Propertius:Elegies:1.22','Propertius:Elegies:2.11']
 metrics={}
 for mode in ['equal_couplet','equal_poem']:
  co=average(original,vo,mode);cg=average(generated,vg,mode)
  labels=['Sulpicia','Synthetic']+list(refs);centroids=[co,cg]
  for g,pp in refs.items():
   ii=[i for i,r in enumerate(allrows) if r['cv_group'] in pp]
   centroids.append(average([allrows[i] for i in ii],cache['embeddings'][ii],mode))
  c=np.stack(centroids);matrix=c@c.T
  metrics[mode]={'labels':labels,'cosine':matrix.tolist(),'sulpicia_vs_synthetic':float(co@cg)}
 # Relabel exactly the same couplets as a single long poem; the encoder never sees labels.
 merged=[dict(r,cv_group='Synthetic:one_40_line_poem') for r in generated]
 regroup={}
 for mode in metrics:
  small=average(generated,vg,mode);large=average(merged,vg,mode);s=average(original,vo,mode)
  regroup[mode]={'original_six_poems_vs_one_long_poem':float(small@large),'max_coordinate_change':float(np.abs(small-large).max()),'sulpicia_vs_six_poems':float(s@small),'sulpicia_vs_one_long_poem':float(s@large)}
 assert regroup['equal_couplet']['max_coordinate_change']==0
 original_lines=[l for r in original for l in r['model_text'].splitlines()]
 synthetic_lines=[l for r in generated for l in r['model_text'].splitlines()]
 corpusverse={normalize(l) for r in allrows for l in r['text'].splitlines()}
 overlaps=[l for p in poemrecords for l in p['lines'] if normalize(l) in corpusverse]
 results={'metrics':metrics,'regrouping_control':regroup,'counts':{'poems':6,'lines':40,'couplets':20,'line_counts':LENGTHS,'original_words':sum(len(l.split()) for l in original_lines),'synthetic_words':sum(len(l.split()) for l in synthetic_lines)},'exact_line_matches_to_archived_comparison_corpus':overlaps,'baseline_rerun_vs_archived':float(center(vo)@center(cache['embeddings'][ix]))}
 (OUT/'results.json').write_text(json.dumps(results,indent=2))
 plot(metrics);report(results,poemrecords)
 print(json.dumps(results,indent=2))

def plot(metrics):
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
 m=metrics['equal_couplet'];mat=np.array(m['cosine']);labels=m['labels']
 fig,ax=plt.subplots(figsize=(9.5,7.8))
 low=np.floor(mat.min()*100)/100;im=ax.imshow(mat,cmap='YlGnBu',vmin=low,vmax=1)
 names=['Sulpicia','Synthetic\nshort poems','Garland','Tibullus','Propertius','Ovid','Short\nPropertius']
 ax.set(xticks=range(len(labels)),yticks=range(len(labels)),xticklabels=names,yticklabels=names)
 for i in range(len(labels)):
  for j in range(len(labels)):
   ax.text(j,i,f'{mat[i,j]:.4f}',ha='center',va='center',fontsize=10,color='white' if mat[i,j]>low+.65*(1-low) else '#172b3a')
 ax.set_title('A short-poem control on unrelated topics',loc='left',pad=20,fontweight='bold',fontsize=18)
 fig.colorbar(im,ax=ax,shrink=.75,label='Cosine similarity · expanded color scale')
 fig.text(.12,.025,'Frozen LatinBERT • equal couplet weights • synthetic and Sulpicia: 6 poems / 40 lines each\nSynthetic verse is approximately elegiac; high similarity is not an authorship probability.',fontsize=9,color='#475569')
 fig.tight_layout(rect=[0,.06,1,1])
 for ext in ['png','svg']:fig.savefig(OUT/f'comparison.{ext}',dpi=180,bbox_inches='tight')
 plt.close(fig)

def report(r,poems):
 m=r['metrics']['equal_couplet'];mat=np.array(m['cosine']);labels=m['labels']
 table='<table><tr><th>Reference</th><th>Sulpicia average</th><th>Synthetic average</th></tr>'+''.join(f'<tr><td>{g}</td><td>{mat[0,j]:.6f}</td><td>{mat[1,j]:.6f}</td></tr>' for j,g in enumerate(labels) if j>1)+'</table>'
 limits='''This is an exploratory synthetic control, not a test that isolates poem length. Topic, vocabulary, narrative voice, syntax, poetic quality, metre and AI generation all differ from the ancient poems. The generated poems use deliberately simple Latin and repeated constructions. They are not independent ancient-author samples. The draft targets elegiac couplets but is only approximate: 39 of 40 lines were accepted by CLTK’s scanner with supplied vowel lengths; one was not. Automatic acceptance is not independent proof of correct metre or idiom. Text was frozen before embedding; no poems were selected or revised because of their cosine scores. Exact line counts and total couplet count match Sulpicia; word counts are reported rather than forced to match.'''
 explanation='''Our model sees only individual couplets, with no poem title, poem ID, line number, or total poem length. With equal-couplet averaging, regrouping these same 20 couplets as one 40-line poem produces exactly the same vector. Thus the number of lines per poem cannot directly cause a change through the encoder or this averaging formula. Real short poems may nevertheless have different language and structure, and a collection with fewer couplets has a noisier average. Equal-poem weighting adds a separate dependence on grouping because each normalized poem mean receives equal weight.'''
 blocks=''.join(f'<h3>{p["topic"]} ({len(p["lines"])} lines)</h3><pre>{html.escape(chr(10).join(p["lines"]))}</pre>' for p in poems)
 rg=r['regrouping_control'];c=r['counts']
 body=f'''<h1>Synthetic short Latin poems versus Sulpicia</h1><p>Six poems on unrelated topics, with the same line-count profile as Sulpicia: 10, 8, 4, 6, 6, 6. No new training.</p><p class="lead"><strong>Sulpicia–synthetic cosine: {mat[0,1]:.6f}</strong> with equal-couplet weighting; {r['metrics']['equal_poem']['sulpicia_vs_synthetic']:.6f} with equal-poem weighting.</p>{table}<img src="comparison.png" alt="Pairwise cosine similarities including generated short poems"><h2>What this says about length</h2><p>{explanation}</p><p>Relabeling the synthetic corpus as one long poem changes the equal-couplet vector by exactly zero. Under equal-poem weighting, similarity to Sulpicia changes from {rg['equal_poem']['sulpicia_vs_six_poems']:.6f} to {rg['equal_poem']['sulpicia_vs_one_long_poem']:.6f}, solely through reweighting.</p><p>{limits}</p><h2>Method</h2><p>Original Sulpicia and synthetic couplets are encoded in adjacent pairs within the same batches using the previous frozen LatinBERT encoder. Equal-word pooling of the last hidden layer, followed by normalization, is unchanged. Primary collection averages weight all couplets equally; secondary averages weight normalized poem vectors equally. Reference vectors are reused unchanged. Sulpicia has {c['original_words']} normalized words; the synthetic corpus has {c['synthetic_words']}. No complete synthetic line matches a line in the archived comparison inputs ({len(r['exact_line_matches_to_archived_comparison_corpus'])} exact matches). This is not a general originality search.</p><h2>The complete synthetic corpus</h2>{blocks}<h2>Data and reproducibility</h2><p><a href="poems.txt">Poems</a> · <a href="corpus.json">Corpus metadata</a> · <a href="results.json">Results</a> · <a href="inputs.jsonl">Exact model inputs</a> · <a href="scansion_audit.json">Scansion audit</a> · <a href="manifest.json">Provenance</a> · <a href="analyze.py">Code</a></p><p>Scansion tool: <a href="https://v1.cltk.org/en/latest/cltk.prosody.lat.html">CLTK 1.5.0</a>. Its supplied macrons and heuristic corrections are recorded, not treated as a critical edition.</p>'''
 css='body{max-width:1050px;margin:40px auto;padding:0 24px;font:17px/1.6 system-ui;color:#172b3a}h1{font-size:34px}h2{margin-top:38px}img{width:100%}td,th{padding:10px;border-bottom:1px solid #ddd;text-align:left}table{width:100%;border-collapse:collapse}th,.lead{background:#edf4f7}.lead{padding:18px}pre{white-space:pre-wrap;font:16px/1.7 Georgia;background:#f6f7f8;padding:18px}a{color:#17658a}'
 (OUT/'report.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Synthetic short Latin poems</title><style>'+css+'</style><main>'+body+'</main></html>')
 (OUT/'README.md').write_text('# Synthetic short Latin poems\n\n'+f'Sulpicia–synthetic cosine: {mat[0,1]:.6f}.\n\n'+explanation+'\n\n'+limits+'\n\nSee report.html for graphs, texts and exact data.\n')
if __name__=='__main__':main()
