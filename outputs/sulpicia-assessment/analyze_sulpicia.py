"""Post-hoc descriptive assessment of published Sulpicia groupings using saved results.

No new author labels are fitted; no p-values or authorship probabilities are inferred.
"""
from pathlib import Path
import csv,json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent
OLD=OUT.parent/'tibullus-authorship'
EXT=OUT.parent/'tibullus-external-comparison'
CORE=['XIII','XIV','XV','XVI','XVII','XVIII']
def matrix(name):
    rows=list(csv.reader((OLD/name).open()))
    return rows[0][1:],np.array([[float(v) for v in row[1:]] for row in rows[1:]])

def main():
    results={'core':CORE,'extended':['IX','XI']+CORE,'whole_cycle':['VIII','IX','X','XI','XII']+CORE,
        'analysis_type':'Post-hoc descriptive summary of unchanged prior results; no independent authorship test',
        'matrices':{}}
    files=['c4_raw_last4_centered_cosine.csv','c4_function_last4_centered_cosine.csv',
           'c4_mask50_last4_centered_cosine.csv','c4_mask100_last4_centered_cosine.csv',
           'style_consensus.csv','matched4verse_mean_affinity.csv']
    for fn in files:
        labels,m=matrix(fn);ix={s:i for i,s in enumerate(labels)}
        outsiders=[s for s in labels if s not in CORE+['VII','Epitaph']]
        intra=[m[ix[a],ix[b]] for i,a in enumerate(CORE) for b in CORE[i+1:]]
        cross=[m[ix[a],ix[b]] for a in CORE for b in outsiders]
        nearest={a:labels[max((i for i in range(len(labels)) if i!=ix[a]),key=lambda i:m[ix[a],i])] for a in CORE}
        affinity=sorted([{'poem':a,'mean_affinity_to_core':float(np.mean([m[ix[a],ix[b]] for b in CORE]))} for a in outsiders],key=lambda r:-r['mean_affinity_to_core'])
        results['matrices'][fn]={'mean_within_core':float(np.mean(intra)),'mean_core_to_other_elegiacs':float(np.mean(cross)),
            'difference':float(np.mean(intra)-np.mean(cross)),'within_pair_count':len(intra),'between_pair_count':len(cross),
            'nearest_neighbor_all_21':nearest,'core_members_with_core_nearest_neighbor':sum(s in CORE for s in nearest.values()),
            'outsider_affinity_to_core':affinity,'input_sha256':hashlib.sha256((OLD/fn).read_bytes()).hexdigest()}
    poems=json.loads((OLD/'poems.json').read_text())
    results['poems']=[{'poem':p['id'],'verses':len(p['lines']),'incipit':p['lines'][0]} for p in poems if p['id'] in results['whole_cycle']]
    results['core_total_verses']=sum(p['verses'] for p in results['poems'] if p['poem'] in CORE)
    verification=json.loads((EXT/'verification_results.json').read_text())
    results['verification_context']=[r for r in verification if r['scenario']=='elegiac_three' and r['method']=='bert_function_centroid']
    pred=json.loads((EXT/'target_predictions.json').read_text())
    results['four_line_reference_classifier_comparisons']=[r for r in pred if r['poem'].replace('Disputed ','') in CORE and r['scenario']=='elegiac_three' and r['reference_length']==4 and r['method'] in ['bert_function_svm','char_3_5_svm']]
    (OUT/'assessment_data.json').write_text(json.dumps(results,indent=2))
    with (OUT/'group_affinities.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['matrix','poem','mean_affinity_to_core'])
        for name,entry in results['matrices'].items():
            for r in entry['outsider_affinity_to_core']:w.writerow([name,r['poem'],r['mean_affinity_to_core']])
    labels,m=matrix('matched4verse_mean_affinity.csv');chosen=CORE+['VIII','IX','X','XI','XII','XX'];ids=[labels.index(s) for s in chosen]
    x=m[np.ix_(ids,ids)].copy();np.fill_diagonal(x,np.nan)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    fig,ax=plt.subplots(figsize=(8,7.5));cmap=plt.get_cmap('viridis').copy();cmap.set_bad('#eeeeea')
    im=ax.imshow(x,vmin=0,vmax=1,cmap=cmap)
    ax.set_xticks(range(len(chosen)),chosen);ax.set_yticks(range(len(chosen)),chosen)
    ax.axhline(5.5,color='white',lw=2);ax.axvline(5.5,color='white',lw=2)
    for (i,j),v in np.ndenumerate(x):
        if np.isfinite(v):ax.text(j,i,f'{v:.2f}',ha='center',va='center',fontsize=8,color='white' if v<.6 else '#172b30')
    ax.set_title('Sulpicia candidates: four-verse comparisons\nCore six first; related cycle and poem XX as contrasts',pad=16,fontsize=13)
    cb=fig.colorbar(im,ax=ax,fraction=.045,pad=.04);cb.set_label('Relative style affinity (not probability)')
    fig.text(.5,.02,'Existing ensemble, averaged over 500 four-verse sampling runs.\nThis ensemble performed weakly in external authorship validation.',ha='center',fontsize=9)
    fig.subplots_adjust(bottom=.12)
    for ext in ['png','svg']:fig.savefig(OUT/f'sulpicia_affinities.{ext}',dpi=180,bbox_inches='tight')
    print(json.dumps({k:{'within':v['mean_within_core'],'outside':v['mean_core_to_other_elegiacs'],
        'nearest_core':v['core_members_with_core_nearest_neighbor']} for k,v in results['matrices'].items()},indent=2))

if __name__=='__main__':main()
