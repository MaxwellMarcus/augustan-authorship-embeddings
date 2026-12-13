"""Leakage-controlled comparison of frozen embeddings and classical stylometry."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,json,time,warnings
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import StandardScaler,normalize
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix
from style import units,FUNCTION_WORDS

OUT=Path(__file__).resolve().parent
METHODS=['bert_raw_centroid','bert_function_centroid','bert_mask50_centroid','bert_mask100_centroid','bert_function_svm',
         'burrows_delta_100','cosine_delta_100','function_svm','char_3_5_svm','masked_char_3_5_svm','grammar_svm','old_rank_consensus']
SCENARIOS={'all_five':None,'elegiac_three':'elegiac','hexameter_three':'hexameter'}

def gramcounts(tt):
    c=Counter();lines=defaultdict(list)
    for t in tt:
        c['pos:'+t['upos']]+=1;lines[t['line']].append(t)
        for f in t['feats'].split('|'):
            if f.split('=')[0] in {'Case','Number','Mood','Tense','Voice','VerbForm'}:c['morph:'+f]+=1
    for ts in lines.values():
        c['first:'+ts[0]['upos']]+=1;c['last:'+ts[-1]['upos']]+=1;c['line_words:'+str(min(12,len(ts)))]+=1
        for a,b in zip(ts,ts[1:]):c['bigram:'+a['upos']+'>'+b['upos']]+=1
    return {k:v/max(len(tt),1) for k,v in c.items()}

def make_sample(d,di,tt,bi,z,sid,verses):
    us=[(w,f) for t in tt for w,f in units(t)];words=[t['norm'] for t in tt]
    embeddings={}
    for view in ['raw','function','mask50','mask100']:
        weights=z[view+'_weights'][bi];embeddings[view]=np.average(z[view][bi],axis=0,weights=weights) if weights.sum() else np.zeros(768)
    fw=Counter(w for w,f in us if f)
    return {'id':sid,'doc':di,'group':d['cv_group'],'author':d['author'],'work':d['work'],'book':d['book'],
            'meter':d['meter'],'split':d['split'],'verses':verses,'words':len(words),'text':' '.join(words),
            'masked':' '.join(w if f else '*' for w,f in us),'wordcounts':Counter(words),
            'function':{w:v/max(len(words),1) for w,v in fw.items()},'grammar':gramcounts(tt),'emb':embeddings,'blocks':bi}

def build_samples(docs,blocks,z,length):
    samples=[]
    byseg=defaultdict(list)
    for i,b in enumerate(blocks):byseg[(b['doc'],b['segment'])].append(i)
    for (di,si),bis in byseg.items():
        d=docs[di]
        if d['split']=='target':continue
        for start in range(0,len(bis),length//4):
            bi=bis[start:start+length//4]
            if sum(blocks[b]['end']-blocks[b]['start'] for b in bi)!=length:continue
            tt=[t for b in bi for t in blocks[b]['tokens']]
            sid=d['id']+f' segment{si} offset{blocks[bi[0]]["start"]}'
            samples.append(make_sample(d,di,tt,bi,z,sid,length))
    return samples

def sample_weights(rows):
    groupn=Counter(r['group'] for r in rows);authors=defaultdict(set)
    for r in rows:authors[r['author']].add(r['group'])
    w=np.array([1/(len(authors[r['author']])*groupn[r['group']]) for r in rows]);return w/w.mean()

def freqmat(rows,vocab):
    return np.array([[r['wordcounts'].get(w,0)/r['words'] for w in vocab] for r in rows])

class Model:
    def __init__(self,method):self.method=method
    def fit(self,rows,fit_classifier=True):
        self.authors=sorted({r['author'] for r in rows});self.y=np.array([r['author'] for r in rows]);self.w=sample_weights(rows)
        method=self.method
        if method.startswith('bert_'):
            self.view=method.split('_')[1];x=np.stack([r['emb'][self.view] for r in rows])
            self.mean=np.average(x,axis=0,weights=self.w);x=normalize(x-self.mean)
        elif method in ['burrows_delta_100','cosine_delta_100']:
            # Select frequency vocabulary using training authors/groups with balanced contributions.
            counts=Counter()
            for r,w in zip(rows,self.w):
                for token,count in r['wordcounts'].items():counts[token]+=w*count/r['words']
            self.vocab=[x for x,_ in counts.most_common(100)]
            x=freqmat(rows,self.vocab);self.mean=np.average(x,axis=0,weights=self.w)
            self.sd=np.sqrt(np.average((x-self.mean)**2,axis=0,weights=self.w));self.sd=np.maximum(self.sd,1e-8)
            x=(x-self.mean)/self.sd
        elif method in ['char_3_5_svm','masked_char_3_5_svm']:
            self.field='masked' if method.startswith('masked') else 'text'
            self.vectorizer=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,max_features=20000,sublinear_tf=True)
            x=self.vectorizer.fit_transform([r[self.field] for r in rows])
        elif method in ['function_svm','grammar_svm']:
            self.field='function' if method=='function_svm' else 'grammar';self.vectorizer=DictVectorizer(sparse=False)
            x=self.vectorizer.fit_transform([r[self.field] for r in rows]);self.scaler=StandardScaler()
            x=self.scaler.fit_transform(x,sample_weight=self.w)
        elif method=='old_rank_consensus':
            self.children=[Model('bert_'+v+'_centroid').fit(rows) for v in ['function','mask50','mask100']]
            self.vectorizer=DictVectorizer(sparse=False)
            f=[{**{'fw:'+k:v for k,v in r['function'].items()},**r['grammar']} for r in rows]
            x=self.vectorizer.fit_transform(f);x=np.sqrt(x/np.maximum(x.sum(1,keepdims=True),1e-12))
        else:raise ValueError(method)
        if method.endswith('_svm') and not fit_classifier:return self
        if method.endswith('_svm'):
            self.clf=LinearSVC(C=1,dual='auto',max_iter=10000,random_state=20261117)
            self.clf.fit(x,self.y,sample_weight=self.w)
        else:
            self.centroids=np.stack([np.average(x[self.y==a],axis=0,weights=self.w[self.y==a]) for a in self.authors])
        return self
    def score(self,rows):
        method=self.method
        if method.startswith('bert_'):
            x=normalize(np.stack([r['emb'][self.view] for r in rows])-self.mean)
        elif method in ['burrows_delta_100','cosine_delta_100']:x=(freqmat(rows,self.vocab)-self.mean)/self.sd
        elif method in ['char_3_5_svm','masked_char_3_5_svm']:x=self.vectorizer.transform([r[self.field] for r in rows])
        elif method in ['function_svm','grammar_svm']:x=self.scaler.transform(self.vectorizer.transform([r[self.field] for r in rows]))
        elif method=='old_rank_consensus':
            # A reference-centroid adaptation of the earlier rank ensemble, not an exact reproduction of all-pairs ranking.
            ss=[child.score(rows) for child in self.children]
            f=[{**{'fw:'+k:v for k,v in r['function'].items()},**r['grammar']} for r in rows]
            x=self.vectorizer.transform(f);x=np.sqrt(x/np.maximum(x.sum(1,keepdims=True),1e-12))
            structural=normalize(x)@normalize(self.centroids).T
            n=len(self.authors)-1
            nr=np.mean([(rankdata(s,axis=1)-1)/n for s in ss],axis=0)
            return (nr+(rankdata(structural,axis=1)-1)/n)/2
        if method.endswith('_svm'):return self.clf.decision_function(x)
        if method=='burrows_delta_100':return -cdist(x,self.centroids,metric='cityblock')/x.shape[1]
        return normalize(x)@normalize(self.centroids).T

def evaluate_predictions(records,bootstrap=1000):
    bygroup=defaultdict(list);aof={}
    for r in records:bygroup[r['group']].append(float(r['correct']));aof[r['group']]=r['author']
    authors=sorted(set(aof.values()));scores={a:np.array([np.mean(v) for g,v in bygroup.items() if aof[g]==a]) for a in authors}
    score=float(np.mean([v.mean() for v in scores.values()]));rng=np.random.default_rng(20261117)
    boot=[np.mean([rng.choice(v,len(v),replace=True).mean() for v in scores.values()]) for _ in range(bootstrap)]
    return {'balanced_group_accuracy':score,'ci_low':float(np.quantile(boot,.025)),'ci_high':float(np.quantile(boot,.975)),
            'groups':len(bygroup),'passages':len(records),'author_accuracy':{a:float(v.mean()) for a,v in scores.items()},
            'author_groups':{a:len(v) for a,v in scores.items()}}

def make_folds(rows):
    groups=sorted(set(r['group'] for r in rows));ga={r['group']:r['author'] for r in rows}
    splitter=StratifiedKFold(5,shuffle=True,random_state=20261117);fold={}
    for fi,(_,test) in enumerate(splitter.split(groups,[ga[g] for g in groups])):
        for i in test:fold[groups[i]]=fi
    return fold

def main():
    docs=json.loads((OUT/'annotated_corpus.json').read_text());blocks=json.loads((OUT/'blocks.json').read_text())
    packed=np.load(OUT/'block_embeddings.npz');z={k:packed[k] for k in packed.files}
    allresults=[];prediction_records=[];targets=[];transfer=[];holdout=[];fold_audit=[];t0=time.time()
    for length in [4,8,16,32]:
        samples=build_samples(docs,blocks,z,length)
        for scenario,meter in SCENARIOS.items():
            rows=[r for r in samples if r['split']=='main' and (meter is None or r['meter']==meter)]
            folds=make_folds(rows);authors=sorted({r['author'] for r in rows})
            fold_audit.extend({'scenario':scenario,'length':length,'group':g,'fold':f} for g,f in folds.items())
            for method in METHODS:
                predictions=[]
                for fold in range(5):
                    train=[r for r in rows if folds[r['group']]!=fold];test=[r for r in rows if folds[r['group']]==fold]
                    assert not ({r['group'] for r in train}&{r['group'] for r in test})
                    model=Model(method).fit(train);scores=model.score(test);pred=np.argmax(scores,axis=1)
                    for q,s,ix in zip(test,scores,pred):
                        ordered=np.sort(s)
                        predictions.append({'scenario':scenario,'length':length,'method':method,'sample':q['id'],'group':q['group'],
                            'author':q['author'],'predicted':model.authors[ix],'correct':bool(model.authors[ix]==q['author']),
                            'margin':float(ordered[-1]-ordered[-2]),'fold':fold})
                metric=evaluate_predictions(predictions)
                allresults.append({'scenario':scenario,'length':length,'method':method,**metric});prediction_records+=predictions
                print(scenario,length,method,round(metric['balanced_group_accuracy'],3),round(time.time()-t0,1),'s',flush=True)
                # Full-reference fit for target comparisons and a genuinely held-out work.
                model=Model(method).fit(rows)
                if scenario!='hexameter_three':
                    tr=[r for r in samples if r['split']=='transfer']
                    if tr:
                        sc=model.score(tr);pred=np.argmax(sc,axis=1)
                        rec=[{'group':q['group'],'author':q['author'],'correct':model.authors[ix]==q['author']} for q,ix in zip(tr,pred)]
                        transfer.append({'scenario':scenario,'length':length,'method':method,**evaluate_predictions(rec)})
                # Whole target vectors are comparisons; length-specific CV does not calibrate these as probabilities.
                query=[]
                for di,d in enumerate(docs):
                    if d['split']!='target' or (meter is not None and d['meter']!=meter):continue
                    if length>max(4,d['source_total_verses']):continue
                    bi=[i for i,b in enumerate(blocks) if b['doc']==di]
                    tt=[t for s in d['segments'] for t in s['tokens']]
                    query.append(make_sample(d,di,tt,bi,z,d['id'],d['source_total_verses']))
                if query:
                    score=model.score(query)
                    for q,s in zip(query,score):
                        order=np.argsort(-s,kind='stable')
                        targets.append({'scenario':scenario,'reference_length':length,'method':method,'poem':q['id'],
                            'verses':q['verses'],'closest':model.authors[order[0]],'runner_up':model.authors[order[1]],
                            'scores':{a:float(v) for a,v in zip(model.authors,s)}})
            # Stronger split by books or works, fixed before results.
            if length==16:
                def is_train(q):
                    if q['author']=='Tibullus':return q['book']=='1'
                    if q['author']=='Propertius':return q['book'] in ['1','2']
                    if q['author']=='Ovid':return (q['work']=='Amores' and q['book'] in ['1','2']) or (q['work']=='Metamorphoses' and int(q['book'])%2==1)
                    if q['author']=='Horace':return q['work']=='Satires'
                    return q['work']=='Aeneid'
                train=[q for q in rows if is_train(q)];test=[q for q in rows if not is_train(q)]
                for method in METHODS:
                    model=Model(method).fit(train);sc=model.score(test)
                    rec=[{'group':q['group'],'author':q['author'],'correct':model.authors[np.argmax(s)]==q['author']} for q,s in zip(test,sc)]
                    holdout.append({'scenario':scenario,'length':16,'method':method,**evaluate_predictions(rec)})
            # Save progressively so failures cannot discard completed experiments.
            for fn,obj in [('benchmark_results.json',allresults),('heldout_predictions.json',prediction_records),('target_predictions.json',targets),
                           ('ovid_work_transfer.json',transfer),('book_work_holdout.json',holdout),('fold_audit.json',fold_audit)]:
                (OUT/fn).write_text(json.dumps(obj,indent=2))
    with (OUT/'benchmark_results.csv').open('w') as f:
        keys=['scenario','length','method','balanced_group_accuracy','ci_low','ci_high','groups','passages']
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows({k:r[k] for k in keys} for r in allresults)
    print('BENCHMARK FINISHED',len(allresults),flush=True)

if __name__=='__main__':main()
