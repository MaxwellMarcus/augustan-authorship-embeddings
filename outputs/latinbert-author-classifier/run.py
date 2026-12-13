"""Prepare fixed classifier design, train all heads, then evaluate excluded authors once."""
import sys,os
from pathlib import Path
P=Path(__file__).resolve().parent;ROOT=P.parents[1];WORK=ROOT/'work/latinbert-author-classifier'
sys.path.insert(0,str(P/'support'))
os.environ['HF_HUB_OFFLINE']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
import argparse,collections,json,random,time
import numpy as np
import torch
from safetensors.torch import save_file,load_file
from sklearn.metrics import roc_auc_score
from model_utils import dump,digest,loadrows,C,BASE
from prepare import fold_rows,eligible_love
from embed import encode_rows
from classifier import AuthorClassifier,predict,entropy
FOLDS=['Propertius','Tibullus','Ovid'];SEEDS=[20261120,20261121,20261122]
FEATURES=ROOT/'work/latinbert-frozen-head/frozen_features.npz'

def sample_poems(rows):
    rng=random.Random(20261119);groups=collections.defaultdict(list)
    for r in rows:groups[r['cv_group']].append(r)
    result=[]
    for g in sorted(groups):
        rr=sorted(groups[g],key=lambda r:r['id']);result.extend(rng.sample(rr,min(8,len(rr))))
    return result

def weights(rows):
    """Equal author, then poem, then passage weight."""
    groups=collections.defaultdict(set);counts=collections.Counter(r['cv_group'] for r in rows)
    for r in rows:groups[r['author']].add(r['cv_group'])
    return np.array([1/(len(groups)*len(groups[r['author']])*counts[r['cv_group']]) for r in rows])

def mean(v,w):return float(np.average(v,weights=w))
def quantile(v,w,q):
    ii=np.argsort(v,kind='stable');return float(v[ii[np.searchsorted(np.cumsum(w[ii])/w.sum(),q)]])

def describe(p,rows):
    w=weights(rows);h=entropy(p)
    return {'passages':len(rows),'poems':len({r['cv_group'] for r in rows}),
        'mean_probability':np.average(p,axis=0,weights=w).tolist(),
        'mean_normalized_entropy':mean(h,w),'mean_max_probability':mean(p.max(1),w),
        'entropy_of_mean_probability':float(entropy(np.average(p,axis=0,weights=w)[None,:])[0]),
        'mean_total_variation_from_uniform':mean(.5*abs(p-1/p.shape[1]).sum(1),w),
        'fraction_entropy_at_least_095':mean(h>=.95,w)}

def classification(p,rows,authors):
    w=weights(rows);y=np.array([authors.index(r['author']) for r in rows]);pred=p.argmax(1)
    cm=np.zeros((len(authors),len(authors)))
    for i in range(len(authors)):
        selected=y==i
        for j in range(len(authors)):cm[i,j]=float(w[selected & (pred==j)].sum()/w[selected].sum())
    return {'balanced_accuracy':mean(pred==y,w),'balanced_nll':mean(-np.log(np.maximum(p[np.arange(len(y)),y],1e-12)),w),
        'balanced_brier':mean(((p-np.eye(len(authors))[y])**2).sum(1),w),
        'per_author_accuracy':dict(zip(authors,cm.diagonal().tolist())),'row_normalized_confusion':cm.tolist(),**describe(p,rows)}

def prepare():
    assert not (P/'experiment_plan.json').exists()
    designs={}
    for held in FOLDS:
        _,splits=fold_rows(held)
        authors=sorted({r['author'] for r in splits['train']});assert len(authors)==4 and held not in authors
        chosen={s:sample_poems(rr) for s,rr in splits.items() if s!='train'}
        chosen['training_probe']=sample_poems(splits['train'])
        # Restrict primary unfamiliar-author test to love elegy, matching known references.
        chosen['unknown_author_test']=[r for r in chosen['unknown_author_test'] if eligible_love(r)]
        designs[held]={'authors':authors,'ids':{s:[r['id'] for r in rr] for s,rr in chosen.items()},
                      'counts':{s:dict(collections.Counter(r['author'] for r in rr)) for s,rr in chosen.items()}}
        assert all(r['author']!=held for r in splits['train']+splits['validation'])
        assert any(eligible_love(r) for r in chosen['validation'])
    dump(P/'design.json',designs)
    plan={'folds':FOLDS,'seeds':SEEDS,'runs':9,'architecture':'Frozen LatinBERT 768-D word-mean vectors -> nonaffine LayerNorm -> Linear128 -> GELU -> Dropout0.3 -> Linear4 -> softmax',
        'trainable_parameters':sum(p.numel() for p in AuthorClassifier().parameters()),
        'objective':'Ordinary four-class cross entropy; no label smoothing, unknown examples, entropy maximization, or temperature scaling',
        'sampler':'Each batch: 4 known authors, 4 distinct poems/author, 4 random couplets/poem; balanced authors and poems, with replacement only within poems with fewer than 4 couplets',
        'lr':.001,'weight_decay':.05,'warmup':100,'max_updates':3000,'validation_interval':50,'patience':8,'minimum_nll_improvement':.002,
        'selection':'Minimum known-author validation NLL, weighted equally by author then poem; identity/random initial checkpoint eligible; stop after 8 checks without improvement >.002; lock all 9 before current outer evaluation',
        'features_sha256':digest(FEATURES),'base_sha256':digest(BASE/'model.safetensors'),'corpus_sha256':digest(C/'training_pool.jsonl'),
        'fold_sha256':{h:digest(C/f'fold_without_{h.lower()}.jsonl') for h in FOLDS},'design_sha256':digest(P/'design.json'),
        'code_sha256':{f:digest(P/f) for f in ['run.py','classifier.py']},
        'evaluation':'Known test four-class balanced accuracy/NLL; excluded author per-passage entropy, maximum probability and distance to uniform; same-love-elegy novelty AUC using normalized entropy, plus +/-2-word matched ranking; average known reference authors and poems equally',
        'threshold':'90th weighted percentile of entropy on known-author validation love elegy; report unknown rejection and known test false rejection with strict > threshold; no guarantee of 10% future rejection',
        'uniformity':'Normalized entropy >= .95 is a descriptive near-uniform threshold only; mean entropy evaluated separately from entropy of mean prediction',
        'meter_diagnostic':'Also report entropy conditional on the known love-elegy author labels, renormalizing their softmax mass, alongside four-class output',
        'unit':'Primary one couplet; secondary per-poem mean of up to 8 sampled couplet probabilities, explicitly variable text amount',
        'known_validation_reuse':'Validation selects checkpoint and sets rejection threshold; it is not an independent calibration guarantee',
        'interpretation':'Different task from prior same-author pair AUC; not directly comparable. Uniformity is neither necessary nor sufficient for novelty. No claim about shared identity of unknown poems.',
        'book_III_used':False,'Grattius_used':False,'created_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    dump(P/'experiment_plan.json',plan);print('PREPARED',json.dumps(plan),flush=True)

class Sampler:
    def __init__(self,rows,authors,seed):
        self.rng=random.Random(seed);self.authors=authors;self.bank=collections.defaultdict(lambda:collections.defaultdict(list));self.exposures=collections.Counter()
        for i,r in enumerate(rows):self.bank[r['author']][r['cv_group']].append(i)
    def sample(self):
        indices=[];labels=[]
        for label,a in enumerate(self.authors):
            for g in self.rng.sample(sorted(self.bank[a]),4):
                pool=self.bank[a][g];ii=self.rng.sample(pool,min(4,len(pool)))
                while len(ii)<4:ii.append(self.rng.choice(pool))
                indices+=ii;labels +=[label]*4
        self.exposures.update(indices);return indices,torch.tensor(labels)

def train():
    plan=json.loads((P/'experiment_plan.json').read_text());designs=json.loads((P/'design.json').read_text())
    assert digest(FEATURES)==plan['features_sha256']
    for f,sha in plan['code_sha256'].items():assert digest(P/f)==sha
    data=np.load(FEATURES);lookup={x:i for i,x in enumerate(data['ids'])};z=data['vectors']
    for held,d in designs.items():
        rows,splits=fold_rows(held);byid={r['id']:r for r in rows};tr=splits['train'];authors=d['authors']
        assert all(r['author'] in authors and r['split']=='train' for r in tr)
        x=torch.from_numpy(z[[lookup[r['id']] for r in tr]])
        probes={s:[byid[i] for i in d['ids'][s]] for s in ['validation','training_probe']}
        px={s:z[[lookup[r['id']] for r in rr]] for s,rr in probes.items()}
        for seed in SEEDS:
            name=f'{held.lower()}_{seed}';out=P/'runs'/name;out.mkdir(parents=True,exist_ok=True)
            assert not (out/'manifest.json').exists()
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            model=AuthorClassifier();sampler=Sampler(tr,authors,seed);opt=torch.optim.AdamW(model.parameters(),lr=plan['lr'],weight_decay=plan['weight_decay'])
            history=[];best=float('inf');best_step=0;stale=0;start=time.monotonic()
            def assess(step,loss=None):
                nonlocal best,best_step,stale
                pp=predict(model,px['validation']);metrics=classification(pp,probes['validation'],authors)
                improved=metrics['balanced_nll']<best-plan['minimum_nll_improvement']
                if improved:best=metrics['balanced_nll'];best_step=step;stale=0;save_file(model.state_dict(),out/'classifier.safetensors')
                else:stale+=1
                history.append({'step':step,'loss':loss,'validation':metrics,'selected_step':best_step})
                dump(out/'history.json',history);dump(P/'status.json',{'status':'training','run':name,'step':step,'selected_step':best_step})
                print('TRAIN',name,step,'nll',round(metrics['balanced_nll'],4),'acc',round(metrics['balanced_accuracy'],3),'best',best_step,flush=True)
            assess(0)
            for step in range(1,plan['max_updates']+1):
                model.train();ii,labels=sampler.sample()
                for pg in opt.param_groups:pg['lr']=plan['lr']*min(1,step/plan['warmup'])
                opt.zero_grad(set_to_none=True);loss=torch.nn.functional.cross_entropy(model(x[ii]),labels)
                assert torch.isfinite(loss);loss.backward();assert torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(),1));opt.step()
                if step%plan['validation_interval']==0:
                    assess(step,float(loss.detach()))
                    if stale>=plan['patience']:break
            model.load_state_dict(load_file(out/'classifier.safetensors'));valp=predict(model,px['validation']);val=classification(valp,probes['validation'],authors)
            assert abs(val['balanced_nll']-best)<1e-10
            vi=[i for i,r in enumerate(probes['validation']) if eligible_love(r)];vr=[probes['validation'][i] for i in vi]
            threshold=quantile(entropy(valp[vi]),weights(vr),.9)
            dump(out/'classifier.json',{'authors':authors,'held_author':held,'entropy_rejection_threshold':threshold,'threshold_scope':'known validation love elegy, couplets','probabilities_calibrated':False})
            m={'status':'complete','held_author':held,'seed':seed,'authors':authors,'selected_step':best_step,'completed_updates':step,
               'training_seconds':time.monotonic()-start,'validation':val,'training_probe':classification(predict(model,px['training_probe']),probes['training_probe'],authors),
               'entropy_rejection_threshold':threshold,'classifier_sha256':digest(out/'classifier.safetensors'),
               'plan_sha256':digest(P/'experiment_plan.json'),'base_loaded_during_training':False,'held_author_used_in_training_or_selection':False,'validation_reload_nll_error':abs(val['balanced_nll']-best)}
            dump(out/'manifest.json',m);dump(out/'exposures.json',{tr[i]['id']:n for i,n in sampler.exposures.items()})
            print('COMPLETE',name,best_step,step,flush=True)
    assert digest(BASE/'model.safetensors')==plan['base_sha256']
    dump(P/'selection_locked.json',{'runs':{f'{h.lower()}_{s}':digest(P/'runs'/f'{h.lower()}_{s}'/'classifier.safetensors') for h in FOLDS for s in SEEDS},
        'locked_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})

def cache_test():
    assert (P/'selection_locked.json').exists()
    from transformers import AutoModel,PreTrainedTokenizerFast
    designs=json.loads((P/'design.json').read_text());corpus={r['id']:r for r in loadrows(C/'training_pool.jsonl')}
    ids=sorted({i for d in designs.values() for s in ['known_author_test','unknown_author_test'] for i in d['ids'][s]})
    rows=[corpus[i] for i in ids];device='mps' if torch.backends.mps.is_available() else 'cpu'
    tok=PreTrainedTokenizerFast.from_pretrained(BASE,local_files_only=True)
    model=AutoModel.from_pretrained(BASE,local_files_only=True,torch_dtype=torch.float16 if device=='mps' else torch.float32).to(device).eval();model.requires_grad_(False)
    with torch.inference_mode():z=encode_rows(rows,tok,model,device,batch_size=24)
    assert np.isfinite(z).all();np.savez_compressed(WORK/'test_features.npz',ids=np.array(ids),vectors=z)
    dump(P/'test_cache_manifest.json',{'rows':len(rows),'sha256':digest(WORK/'test_features.npz'),'extraction_device':device,'all_base_parameters_frozen':not any(p.requires_grad for p in model.parameters())})
    print('TEST CACHE',len(rows),flush=True)

def novelty(kp,kr,up,ur,threshold):
    kh=entropy(kp);uh=entropy(up);kw=weights(kr);uw=weights(ur)
    auc=float(roc_auc_score([0]*len(kh)+[1]*len(uh),np.r_[kh,uh],sample_weight=np.r_[kw,uw]))
    # Weighted pairwise ranking, only within +/-2 words and matching meter.
    poem_scores=collections.defaultdict(list);skipped=0
    for i,u in enumerate(ur):
        jj=[j for j,k in enumerate(kr) if k['meter']==u['meter'] and abs(len(k['model_text'].split())-len(u['model_text'].split()))<=2]
        if not jj:skipped+=1;continue
        ww=weights([kr[j] for j in jj]);rank=(uh[i]>kh[jj]).astype(float)+.5*(uh[i]==kh[jj])
        poem_scores[u['cv_group']].append(mean(rank,ww))
    matched=float(np.mean([np.mean(v) for v in poem_scores.values()]))
    return {'entropy_novelty_auc':auc,'word_matched_entropy_ranking_auc':matched,'matched_skipped_unknown_passages':skipped,
            'known_false_rejection_rate':mean(kh>threshold,kw),'unknown_rejection_rate':mean(uh>threshold,uw),
            'threshold':threshold,'known':describe(kp,kr),'unknown':describe(up,ur)}

def poem_means(p,rows):
    groups=collections.defaultdict(list)
    for i,r in enumerate(rows):groups[r['cv_group']].append(i)
    pp=[];rr=[]
    for g,ii in groups.items():pp.append(p[ii].mean(0));rr.append(rows[ii[0]])
    return np.stack(pp),rr

def evaluate():
    assert not (P/'test_results.json').exists()
    plan=json.loads((P/'experiment_plan.json').read_text());designs=json.loads((P/'design.json').read_text());lock=json.loads((P/'selection_locked.json').read_text());assert len(lock['runs'])==9
    assert digest(P/'design.json')==plan['design_sha256']
    corpus={r['id']:r for r in loadrows(C/'training_pool.jsonl')};data=np.load(WORK/'test_features.npz');lookup={x:i for i,x in enumerate(data['ids'])};z=data['vectors']
    results={};checks={}
    for name,sha in lock['runs'].items():
        out=P/'runs'/name;assert digest(out/'classifier.safetensors')==sha
        m=json.loads((out/'manifest.json').read_text());held=m['held_author'];d=designs[held];authors=d['authors']
        model=AuthorClassifier();model.load_state_dict(load_file(out/'classifier.safetensors'))
        kr=[corpus[i] for i in d['ids']['known_author_test']];ur=[corpus[i] for i in d['ids']['unknown_author_test']]
        kp=predict(model,z[[lookup[r['id']] for r in kr]]);up=predict(model,z[[lookup[r['id']] for r in ur]])
        assert np.isfinite(kp).all() and np.isfinite(up).all() and np.max(abs(kp.sum(1)-1))<1e-6
        jj=[i for i,r in enumerate(kr) if eligible_love(r)];love=[kr[j] for j in jj];lp=kp[jj]
        nov=novelty(lp,love,up,ur,m['entropy_rejection_threshold'])
        elegy_authors=sorted({r['author'] for r in love});cols=[authors.index(a) for a in elegy_authors]
        conditional_k=lp[:,cols]/lp[:,cols].sum(1,keepdims=True);conditional_u=up[:,cols]/up[:,cols].sum(1,keepdims=True)
        ck=describe(conditional_k,love);cu=describe(conditional_u,ur)
        ck['mean_probability_mass_on_elegy_authors']=mean(lp[:,cols].sum(1),weights(love));cu['mean_probability_mass_on_elegy_authors']=mean(up[:,cols].sum(1),weights(ur))
        pk,rk=poem_means(kp,kr);pu,ru=poem_means(up,ur);ll=[i for i,r in enumerate(rk) if eligible_love(r)]
        # Poem-level threshold is not calibrated by a couplet-level threshold: report only threshold-free secondary AUROC.
        poem_auc=float(roc_auc_score([0]*len(ll)+[1]*len(ru),np.r_[entropy(pk[ll]),entropy(pu)],sample_weight=np.r_[weights([rk[i] for i in ll]),weights(ru)]))
        result={'authors':authors,'known_test':classification(kp,kr,authors),'same_genre_novelty':nov,
                'conditional_elegy':{'authors':elegy_authors,'known':ck,'unknown':cu},
                'poem_level':{'known_classification':classification(pk,rk,authors),'entropy_novelty_auc':poem_auc,'unknown':describe(pu,ru)},
                'selected_step':m['selected_step']}
        results[name]=result
        np.savez_compressed(out/'test_predictions.npz',known_ids=np.array([r['id'] for r in kr]),known_probabilities=kp,unknown_ids=np.array([r['id'] for r in ur]),unknown_probabilities=up)
        dump(out/'unknown_poems.json',[{'poem':r['cv_group'],'author':r['author'],'probabilities':p.tolist(),'entropy':float(entropy(p[None,:])[0])} for p,r in zip(pu,ru)])
        # Re-read serialized model and verify predictions exactly.
        fresh=AuthorClassifier();fresh.load_state_dict(load_file(out/'classifier.safetensors'))
        error=float(np.max(abs(predict(fresh,z[[lookup[r['id']] for r in ur[:24]]])-up[:24])))
        assert error<1e-6
        checks[name]={'prediction_reload_max_abs_error':error,'validation_reload_nll_error':m['validation_reload_nll_error'],'checkpoint_hash_matches':True}
        print('EVALUATED',name,'known_acc',result['known_test']['balanced_accuracy'],'novelty_auc',nov['entropy_novelty_auc'],'unknown_entropy',nov['unknown']['mean_normalized_entropy'],flush=True)
    summary={}
    for held in FOLDS:
        runs=[results[f'{held.lower()}_{s}'] for s in SEEDS]
        summary[held]={'authors':runs[0]['authors'],
            'known_accuracy':float(np.mean([r['known_test']['balanced_accuracy'] for r in runs])),
            'known_poem_accuracy':float(np.mean([r['poem_level']['known_classification']['balanced_accuracy'] for r in runs])),
            'novelty_auc':float(np.mean([r['same_genre_novelty']['entropy_novelty_auc'] for r in runs])),
            'word_matched_novelty_auc':float(np.mean([r['same_genre_novelty']['word_matched_entropy_ranking_auc'] for r in runs])),
            'known_entropy':float(np.mean([r['same_genre_novelty']['known']['mean_normalized_entropy'] for r in runs])),
            'unknown_entropy':float(np.mean([r['same_genre_novelty']['unknown']['mean_normalized_entropy'] for r in runs])),
            'unknown_max_probability':float(np.mean([r['same_genre_novelty']['unknown']['mean_max_probability'] for r in runs])),
            'unknown_near_uniform_fraction':float(np.mean([r['same_genre_novelty']['unknown']['fraction_entropy_at_least_095'] for r in runs])),
            'unknown_mean_probabilities':np.mean([r['same_genre_novelty']['unknown']['mean_probability'] for r in runs],axis=0).tolist(),
            'known_false_rejection_rate':float(np.mean([r['same_genre_novelty']['known_false_rejection_rate'] for r in runs])),
            'unknown_rejection_rate':float(np.mean([r['same_genre_novelty']['unknown_rejection_rate'] for r in runs])),
            'poem_novelty_auc':float(np.mean([r['poem_level']['entropy_novelty_auc'] for r in runs]))}
    macro={k:float(np.mean([v[k] for v in summary.values()])) for k in summary[FOLDS[0]] if k not in ['authors','unknown_mean_probabilities']}
    dump(P/'test_results.json',{'runs':results,'summary':summary,'macro':macro})
    dump(P/'verification.json',{'runs':checks,'base_unchanged':digest(BASE/'model.safetensors')==plan['base_sha256'],
        'all_models_locked_before_outer_evaluation':True,'outer_author_not_used_for_training_selection_or_thresholds':True,'book_III_used':False})
    dump(P/'status.json',{'status':'complete','completed_runs':9,'evaluation_complete':True})
    print('SUMMARY',json.dumps({'summary':summary,'macro':macro}),flush=True)

if __name__=='__main__':
    torch.set_num_threads(2);ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','train','cache_test','evaluate']);args=ap.parse_args();globals()[args.stage]()
