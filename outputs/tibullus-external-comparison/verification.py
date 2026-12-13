"""Same-author/different-author verification on held-out, distinct source poems."""
from pathlib import Path
from collections import Counter,defaultdict
import json
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score,roc_curve
from sklearn.preprocessing import normalize
from benchmark import Model,build_samples,make_folds,sample_weights,SCENARIOS

OUT=Path(__file__).resolve().parent
METHODS=['bert_raw_centroid','bert_function_centroid','bert_mask50_centroid','bert_mask100_centroid',
         'burrows_delta_100','cosine_delta_100','char_3_5_svm','masked_char_3_5_svm','grammar_svm']

def representation(model,rows):
    m=model.method
    if m.startswith('bert_'):return normalize(np.stack([r['emb'][model.view] for r in rows])-model.mean)
    if 'delta' in m:
        from benchmark import freqmat
        x=(freqmat(rows,model.vocab)-model.mean)/model.sd
        return x if m.startswith('burrows') else normalize(x)
    if m in ['char_3_5_svm','masked_char_3_5_svm']:
        return model.vectorizer.transform([r[model.field] for r in rows]).toarray()
    return normalize(model.scaler.transform(model.vectorizer.transform([r[model.field] for r in rows])))

def pairs(x,rows,method):
    mat=-cdist(x,x,'cityblock')/x.shape[1] if method=='burrows_delta_100' else normalize(x)@normalize(x).T
    a,b=np.triu_indices(len(rows),1)
    combos=['|'.join(sorted([rows[i]['author'],rows[j]['author']])) for i,j in zip(a,b)]
    count=Counter(combos);truth=np.array([rows[i]['author']==rows[j]['author'] for i,j in zip(a,b)])
    w=np.array([1/count[c] for c in combos])
    for same in [False,True]:w[truth==same]/=w[truth==same].sum()
    return truth,mat[a,b],w

def main():
    docs=json.loads((OUT/'annotated_corpus.json').read_text());blocks=json.loads((OUT/'blocks.json').read_text())
    zz=np.load(OUT/'block_embeddings.npz');z={k:zz[k] for k in zz.files};results=[]
    for length in [4,16]:
        samples=build_samples(docs,blocks,z,length)
        for scenario,meter in SCENARIOS.items():
            rows=[r for r in samples if r['split']=='main' and (meter is None or r['meter']==meter)]
            groups=defaultdict(list)
            for r in rows:groups[r['group']].append(r)
            # Exactly one length-matched passage per source group; pairs never share a source group.
            rows=[group[len(group)//2] for group in groups.values()];folds=make_folds(rows)
            for method in METHODS:
                foldsout=[]
                for fold in range(5):
                    train=[r for r in rows if folds[r['group']]!=fold];test=[r for r in rows if folds[r['group']]==fold]
                    model=Model(method).fit(train,fit_classifier=False)
                    yt,st,wt=pairs(representation(model,train),train,method)
                    fpr,tpr,thresholds=roc_curve(yt,st,sample_weight=wt)
                    threshold=thresholds[np.argmax(tpr-fpr)]
                    y,s,w=pairs(representation(model,test),test,method);pred=s>=threshold
                    sensitivity=np.average(pred[y],weights=w[y]);specificity=np.average(~pred[~y],weights=w[~y])
                    foldsout.append({'fold':fold,'auc':float(roc_auc_score(y,s,sample_weight=w)),
                        'balanced_accuracy':float((sensitivity+specificity)/2),'true_positive_rate':float(sensitivity),
                        'false_positive_rate':float(1-specificity),'threshold':float(threshold),'pairs':len(y)})
                results.append({'scenario':scenario,'length':length,'method':method,
                    'auc':float(np.mean([f['auc'] for f in foldsout])),
                    'balanced_accuracy':float(np.mean([f['balanced_accuracy'] for f in foldsout])),
                    'false_positive_rate':float(np.mean([f['false_positive_rate'] for f in foldsout])),
                    'true_positive_rate':float(np.mean([f['true_positive_rate'] for f in foldsout])),
                    'folds':foldsout})
                print(scenario,length,method,round(results[-1]['auc'],3),flush=True)
        (OUT/'verification_results.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':main()
