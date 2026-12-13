"""Within-collection comparisons; descriptive affinities, not authorship probabilities."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,json
import numpy as np
from scipy.stats import rankdata,spearmanr
from scipy.cluster.hierarchy import linkage,fcluster,dendrogram
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from embed import units,FUNCTION_WORDS

OUT=Path(__file__).resolve().parent
VIEWS=['raw','function','mask50','mask100']
STYLE=['function','mask50','mask100']
FAMILIES=['function','grammar','position']

def cosine(x,center=False):
    x=np.asarray(x,dtype=float)
    if center: x=x-x.mean(0)
    x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
    return np.clip(x@x.T,-1,1)

def ranks(m):
    n=len(m); tri=np.triu_indices(n,1); out=np.zeros_like(m)
    out[tri]=(rankdata(m[tri],method='average')-1)/(len(tri[0])-1)
    out+=out.T;np.fill_diagonal(out,1)
    return out

def topmat(m,k=3):
    x=m.copy();np.fill_diagonal(x,-np.inf)
    out=np.zeros(x.shape,dtype=bool)
    for i in range(len(x)): out[i,np.argsort(-x[i],kind='stable')[:k]]=True
    return out

def features(tokens):
    f={name:Counter() for name in FAMILIES}
    for t in tokens:
        for w,isfunc in units(t):
            if isfunc: f['function']['word:'+w]+=1
        f['grammar']['pos:'+t['upos']]+=1
        for feat in t['feats'].split('|'):
            if feat.split('=')[0] in {'Case','Number','Mood','Tense','Voice','VerbForm'}:
                f['grammar']['morph:'+feat]+=1
    byline=defaultdict(list)
    for t in tokens: byline[t['line']].append(t)
    for line,ts in byline.items():
        for a,b in zip(ts,ts[1:]): f['grammar']['bigram:'+a['upos']+'>'+b['upos']]+=1
        for pos,t in [('first',ts[0]),('last',ts[-1])]:
            f['position'][pos+':'+t['upos']]+=1
            f['position'][pos+':'+('function' if t['norm'] in FUNCTION_WORDS else 'content')]+=1
        f['position']['words:'+str(min(len(ts),11))]+=1
    return f

def structsim(counts):
    mats=[]
    for c in counts.values():
        v=np.sqrt(c/np.maximum(c.sum(1,keepdims=True),1))
        mats.append(cosine(v))
    return np.mean(mats,axis=0)

def consensus(mats,structure):
    neural=np.mean([ranks(mats[v]) for v in STYLE],axis=0)
    return (neural+ranks(structure))/2

def save_matrix(name,m,labels):
    with (OUT/(name+'.csv')).open('w') as f:
        w=csv.writer(f);w.writerow(['poem']+labels)
        for name,row in zip(labels,m):w.writerow([name]+[round(float(x),7) for x in row])

def main():
    poems=json.loads((OUT/'annotated_poems.json').read_text());labels=[p['id'] for p in poems];n=len(poems)
    z=np.load(OUT/'block_embeddings.npz');summary={}; allpoem={};mats={}
    for context in [4,8]:
        pidx=z[f'c{context}_poem']
        for view in VIEWS:
            for layer in ['last4','middle4']:
                x=z[f'c{context}_{view}_{layer}'];weight=z[f'c{context}_{view}_weights']
                p=np.stack([np.average(x[pidx==i],axis=0,weights=weight[pidx==i]) for i in range(n)])
                key=f'c{context}_{view}_{layer}'
                allpoem[key]=p;mats[key]=cosine(p,True)
                save_matrix(key+'_centered_cosine',mats[key],labels)
                save_matrix(key+'_uncentered_cosine',cosine(p),labels)
    np.savez_compressed(OUT/'poem_embeddings.npz',labels=np.array(labels),**allpoem)
    pidx=z['c4_poem'];starts=z['c4_start'];ends=z['c4_end']
    bf=[]
    for pi,a,b in zip(pidx,starts,ends): bf.append(features([t for t in poems[pi]['tokens'] if a<=t['line']<b]))
    vocab={family:sorted(set(k for f in bf for k in f[family])) for family in FAMILIES}
    bcounts={family:np.array([[f[family][k] for k in vocab[family]] for f in bf],dtype=float) for family in FAMILIES}
    sf=[]
    for pi,a,b in zip(z['sliding4_poem'],z['sliding4_start'],z['sliding4_end']):
        sf.append(features([t for t in poems[pi]['tokens'] if a<=t['line']<b]))
    scounts={family:np.array([[f[family][k] for k in vocab[family]] for f in sf],dtype=float) for family in FAMILIES}
    counts={family:np.stack([c[pidx==i].sum(0) for i in range(n)]) for family,c in bcounts.items()}
    structure=structsim(counts);save_matrix('structural_similarity',structure,labels)
    (OUT/'structural_features.json').write_text(json.dumps({'features':vocab,'poem_order':labels,'counts':{f:c.tolist() for f,c in counts.items()}},indent=2))
    primary={v:mats[f'c4_{v}_last4'] for v in VIEWS}
    c=consensus(primary,structure);save_matrix('style_consensus',c,labels)
    c8=consensus({v:mats[f'c8_{v}_last4'] for v in VIEWS},structure)
    cmiddle=consensus({v:mats[f'c4_{v}_middle4'] for v in VIEWS},structure)
    cuncentered=consensus({v:cosine(allpoem[f'c4_{v}_last4']) for v in VIEWS},structure)
    save_matrix('style_consensus_8verse',c8,labels);save_matrix('style_consensus_middle',cmiddle,labels)
    save_matrix('style_consensus_uncentered',cuncentered,labels)
    rng=np.random.default_rng(20261117)
    bootstrap=[];matched=[];boot_top=np.zeros((n,n));match_top=np.zeros((n,n));cocluster={k:np.zeros((n,n)) for k in [2,3,4,5,6]}
    groups=[np.where(pidx==i)[0] for i in range(n)]
    sgroups=[np.where(z['sliding4_poem']==i)[0] for i in range(n)]
    for r in range(500):
        for mode,storage in [('bootstrap',bootstrap),('matched',matched)]:
            selected=[rng.choice(g,len(g),replace=True) for g in groups] if mode=='bootstrap' else [rng.choice(g,1) for g in sgroups]
            bank='c4' if mode=='bootstrap' else 'sliding4'
            bm={}
            for v in STYLE:
                x=z[f'{bank}_{v}_last4'];w=z[f'{bank}_{v}_weights']
                bm[v]=cosine(np.stack([np.average(x[g],axis=0,weights=w[g]) for g in selected]),True)
            sourcecounts=bcounts if mode=='bootstrap' else scounts
            bc={f:np.stack([bc[g].sum(0) for g in selected]) for f,bc in sourcecounts.items()}
            cc=consensus(bm,structsim(bc));storage.append(cc)
            top=topmat(cc);mutual=top&top.T
            if mode=='bootstrap':
                boot_top+=mutual
                d=1-cc;np.fill_diagonal(d,0)
                link=linkage(squareform(d,checks=False),method='average')
                for k in cocluster:
                    cl=fcluster(link,k,criterion='maxclust');cocluster[k]+=(cl[:,None]==cl[None,:])
            else: match_top+=mutual
    boot_top/=500;match_top/=500
    bootstrap=np.array(bootstrap);matched=np.array(matched)
    matchedmean=matched.mean(0)
    save_matrix('matched4verse_mean_affinity',matchedmean,labels)
    save_matrix('bootstrap_mutual_top3',boot_top,labels);save_matrix('matched4verse_mutual_top3',match_top,labels)
    for k,x in cocluster.items():save_matrix(f'bootstrap_cocluster_k{k}',x/500,labels)
    # No genre-based re-estimation of model weights: only re-center/rank a subset.
    subset=[i for i,l in enumerate(labels) if l not in ['VII','Epitaph']]
    subm={v:cosine(allpoem[f'c4_{v}_last4'][subset],True) for v in VIEWS}
    subc=consensus(subm,structure[np.ix_(subset,subset)])
    save_matrix('style_consensus_elegiacs_only',subc,[labels[i] for i in subset])
    # Internal diagnostics: can different parts of a poem retrieve one another?
    eligible=[i for i,p in enumerate(poems) if len(p['lines'])>=20]
    split={}
    for mode in ['alternating','contiguous']:
        split[mode]={}
        for v in VIEWS:
            x=z[f'c4_{v}_last4'];w=z[f'c4_{v}_weights'];left=[];right=[]
            for i in eligible:
                g=groups[i]
                a,b=(g[::2],g[1::2]) if mode=='alternating' else (g[:len(g)//2],g[len(g)//2:])
                left.append(np.average(x[a],axis=0,weights=w[a]));right.append(np.average(x[b],axis=0,weights=w[b]))
            zz=np.array(left+right);sim=cosine(zz,True)[:len(eligible),len(eligible):]
            got=np.argmax(sim,axis=1)
            split[mode][v]={'correct':int(np.sum(got==np.arange(len(eligible)))),'total':len(eligible),
                'matches':{labels[i]:labels[eligible[j]] for i,j in zip(eligible,got)}}
    summary['within_poem_split_retrieval']=split
    tri=np.triu_indices(n,1)
    allm={**primary,'structure':structure,'consensus':c}
    summary['matrix_correlations']={a:{b:float(spearmanr(x[tri],y[tri]).statistic) for b,y in allm.items()} for a,x in allm.items()}
    summary['sensitivity_rank_correlations']={name:float(spearmanr(c[tri],xx[tri]).statistic) for name,xx in [('8verse',c8),('middle_layers',cmiddle),('uncentered',cuncentered)]}
    summary['sensitivity_rank_correlations']['matched4verse_mean']=float(spearmanr(c[tri],matchedmean[tri]).statistic)
    # Diagnose sample-size effects, without treating correlated pairs as independent tests.
    lengths=np.array([p['word_count'] for p in poems])
    pairlength=np.minimum(lengths[:,None],lengths[None,:])
    summary['length_correlations']={name:float(spearmanr(mm[tri],pairlength[tri]).statistic)
        for name,mm in [('original_consensus',c),('structure',structure),('matched4verse_mean',matchedmean)]}
    summary['cosine_ranges']={v:{'centered':[float(primary[v][tri].min()),float(primary[v][tri].max())],
        'uncentered':[float(cosine(allpoem[f'c4_{v}_last4'])[tri].min()),float(cosine(allpoem[f'c4_{v}_last4'])[tri].max())]} for v in VIEWS}
    d=1-c;np.fill_diagonal(d,0);link=linkage(squareform(d,checks=False),method='average')
    summary['clusters']={}
    for k in [2,3,4,5,6]:
        cl=fcluster(link,k,criterion='maxclust')
        summary['clusters'][k]={'silhouette':float(silhouette_score(d,cl,metric='precomputed')),
            'groups':[[labels[i] for i in np.where(cl==g)[0]] for g in sorted(set(cl))]}
    summary['poems']={};base_tops={name:topmat(m) for name,m in {**primary,'structure':structure}.items()}
    methods={**primary,'structure':structure,'consensus':c}
    allpairs=[];blo,bhi=np.quantile(bootstrap,[.025,.975],axis=0)
    for i,p in enumerate(poems):
        neighbors={v:[labels[j] for j in np.argsort(-np.where(np.arange(n)==i,-np.inf,m[i]))[:3]] for v,m in methods.items()}
        summary['poems'][p['id']]={'verses':len(p['lines']),'words':p['word_count'],'neighbors':neighbors,
            'blocks4':int(len(groups[i])),'short':len(p['lines'])<12}
        for j in range(i+1,n):
            row={'poem_a':labels[i],'poem_b':labels[j],'consensus_score':float(c[i,j]),
                'matched4_mean_affinity':float(matchedmean[i,j]),
                'bootstrap_95_low':float(blo[i,j]),'bootstrap_95_high':float(bhi[i,j]),
                'bootstrap_mutual_top3':float(boot_top[i,j]),'matched4_mutual_top3':float(match_top[i,j]),
                'mutual_top3_methods':sum(int(base_tops[v][i,j] and base_tops[v][j,i]) for v in STYLE+['structure']),
                'short_text_in_pair':len(p['lines'])<12 or len(poems[j]['lines'])<12,
                'score_8verse':float(c8[i,j]),'score_middle':float(cmiddle[i,j]),'score_uncentered':float(cuncentered[i,j])}
            for v in VIEWS: row[v+'_centered_cosine']=float(primary[v][i,j])
            row['structural_similarity']=float(structure[i,j])
            allpairs.append(row)
    allpairs.sort(key=lambda x:-x['consensus_score'])
    with (OUT/'pairwise_results.csv').open('w') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(allpairs[0]));writer.writeheader();writer.writerows(allpairs)
    summary['ranked_pairs']=allpairs
    summary['robust_edges']=[r for r in allpairs if not r['short_text_in_pair'] and r['mutual_top3_methods']>=3 and r['bootstrap_mutual_top3']>=.5]
    (OUT/'results_summary.json').write_text(json.dumps(summary,indent=2))
    # Static scientific plots: color does not encode an authorship probability.
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(15,7.4),layout='constrained')
    for ax,m,title,cmap,lo,hi in [(axes[0],primary['raw'],'Original-text embedding similarity','RdBu_r',-1,1),
                               (axes[1],c,'Style affinity: relative score','viridis',0,1)]:
        mm=m.copy();np.fill_diagonal(mm,np.nan)
        im=ax.imshow(mm,cmap=cmap,vmin=lo,vmax=hi)
        ax.set_xticks(range(n),labels,rotation=90);ax.set_yticks(range(n),labels)
        ax.set_title(title,pad=14,fontweight='bold');fig.colorbar(im,ax=ax,shrink=.72)
        for tick in ax.get_yticklabels()+ax.get_xticklabels():
            if summary['poems'][tick.get_text()]['short']: tick.set_color('#ae4040')
    fig.suptitle('Tibullus Book III · 21 texts · LatinBERT',fontsize=17,fontweight='bold')
    fig.supxlabel('Red labels: fewer than 12 verses. Affinity is not a probability of common authorship.',fontsize=10)
    fig.savefig(OUT/'comparison_heatmap.png',dpi=180);fig.savefig(OUT/'comparison_heatmap.svg');plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,5.5),layout='constrained')
    dendrogram(link,labels=labels,ax=ax,color_threshold=0,above_threshold_color='#236d7b')
    ax.set_title('Exploratory grouping by style affinity',fontsize=17,fontweight='bold',pad=16)
    ax.set_ylabel('1 − relative affinity');ax.set_xlabel('Branching does not establish separate authors. Short poems have limited evidence.')
    fig.savefig(OUT/'dendrogram.png',dpi=180);plt.close(fig)
    candidates=allpairs[:12];yy=np.arange(len(candidates))
    fig,ax=plt.subplots(figsize=(11,6),layout='constrained')
    ax.barh(yy-.17,[r['bootstrap_mutual_top3'] for r in candidates],height=.32,label='Resample each poem at its own length',color='#236d7b')
    ax.barh(yy+.17,[r['matched4_mutual_top3'] for r in candidates],height=.32,label='One four-verse passage per poem',color='#e0a24b')
    ax.set_yticks(yy,[r['poem_a']+' – '+r['poem_b']+(' *' if r['short_text_in_pair'] else '') for r in candidates]);ax.invert_yaxis()
    ax.set_xlim(0,1);ax.set_xlabel('Fraction of 500 draws where each poem is among the other’s three nearest neighbors')
    ax.set_title('Do the strongest affinities survive resampling?',fontsize=16,fontweight='bold',pad=15)
    ax.legend(loc='lower right',fontsize=9);fig.supxlabel('* At least one poem has fewer than 12 verses. These frequencies are not authorship probabilities.',fontsize=9)
    fig.savefig(OUT/'stability.png',dpi=180);plt.close(fig)
    print(json.dumps({k:summary[k] for k in ['within_poem_split_retrieval','sensitivity_rank_correlations','clusters','robust_edges']},indent=2))
    print('TOP PAIRS',json.dumps(allpairs[:15],indent=2))

if __name__=='__main__':main()
