"""Evaluate the locked intermediate adapter once, without selecting on test results."""
from model_utils import *
from peft import PeftModel
from embed import encode_rows
PREVIOUS=ROOT/'outputs/latinbert-propertius-improved'

def bootstrap(base,new):
    groups=sorted(set(base['poems']) & set(new['poems']))
    delta=np.array([new['poems'][g]['auc']-base['poems'][g]['auc'] for g in groups])
    rng=np.random.default_rng(909);samples=delta[rng.integers(len(delta),size=(5000,len(delta)))].mean(1)
    return {'mean_delta':float(delta.mean()),'conditional_95_percent_interval':np.quantile(samples,[.025,.975]).tolist(),
            'anchor_poems':len(groups),'resamples':5000,'caveat':'Resamples anchor poems only, conditional on shared fixed reference passages. Not full independent uncertainty.'}

def main():
    assert not (P/'test_results.json').exists(),'Refusing to overwrite test evaluation'
    torch.set_num_threads(2)
    manifest=json.loads((P/'manifest.json').read_text());assert manifest['status']=='complete'
    lock=json.loads((P/'selection_locked.json').read_text())
    assert digest(P/'best_adapter/adapter_model.safetensors')==lock['adapter_sha256']
    corpus={r['id']:r for r in loadrows(C/'training_pool.jsonl')}
    fold={f['pair_id']:f for f in loadrows(C/'fold_without_propertius.jsonl')}
    design=json.loads((OLD/'test_design.json').read_text());test=[corpus[x] for x in design['ids']]
    assert all(fold[r['id']]['split'] in ('known_author_test','unknown_author_test') for r in test)
    assert all(fold[r['id']]['split']=='unknown_author_test' for r in test if r['author']=='Propertius')
    train_groups={f['cv_group'] for f in fold.values() if f['split']=='train'}
    val_groups={f['cv_group'] for f in fold.values() if f['split']=='validation'}
    test_groups={r['cv_group'] for r in test}
    assert train_groups.isdisjoint(val_groups) and train_groups.isdisjoint(test_groups) and val_groups.isdisjoint(test_groups)
    dump(P/'test_design.json',{'ids':design['ids'],'legacy_comparisons':design['comparisons'],
        'query_metric':'Propertius anchors, cross-poem positives, Ovid Amores and Tibullus negatives, same meter and +/-2 words; equal reference poems, then equal anchor poems',
        'status':'Exploratory; test previously inspected, no checkpoint selection from these scores'})
    e=Encoder('regularized')
    with e.model.disable_adapter():base=e.embeddings(test)
    vectors={'base':base}
    for name,path in [('previous_large',PREVIOUS/'best_adapter'),('intermediate',P/'best_adapter')]:
        model=e.model.unload();e.model=PeftModel.from_pretrained(model,str(path),is_trainable=False).to(e.device).eval()
        vectors[name]=e.embeddings(test)
        print('EMBEDDED',name,len(test),flush=True)
    idx=[i for i,r in enumerate(test) if r['author'] in ('Tibullus','Propertius') or (r['author']=='Ovid' and r['work']=='Amores')]
    scores={}
    for name,z in vectors.items():
        assert np.isfinite(z).all() and np.max(np.abs(np.linalg.norm(z,axis=1)-1))<1e-5
        scores[name]={'known_love_elegy':love_score(z,test),'legacy':legacy_score(z,design['comparisons']),
                     'propertius_query':query_score(z,test,idx,'Propertius'),
                     'propertius_by_negative_author':{a:query_score(z,test,[i for i in idx if test[i]['author'] in ('Propertius',a)],'Propertius') for a in ('Ovid','Tibullus')}}
    result={'selection':lock,'models':scores,
            'intermediate_vs_base_propertius':bootstrap(scores['base']['propertius_query'],scores['intermediate']['propertius_query']),
            'intermediate_vs_previous_propertius':bootstrap(scores['previous_large']['propertius_query'],scores['intermediate']['propertius_query']),
            'meaning':'AUC measures ranking of same-author versus different-author passages, not attribution probability; 0.5 is chance. Propertius was excluded only from supervised fine-tuning, not necessarily base pretraining.'}
    dump(P/'test_results.json',result)
    np.savez_compressed(P/'test_embeddings.npz',ids=np.array(design['ids']),**vectors)
    reloaded=encode_rows(test[:24],e.tok,e.model,e.device,batch_size=24)
    error=float(np.max(np.abs(reloaded-vectors['intermediate'][:24])));assert error<1e-6
    rows,splits=training_rows();val,_,love_ids=validation_rows(splits,rows)
    val_score=love_score(e.embeddings(val),val,love_ids)
    val_error=abs(val_score['auc']-lock['selected_validation_auc']);assert val_error<1e-6
    probe_ids=json.loads((P/'validation_design.json').read_text())['training_probe_ids']
    probe=[rows[x] for x in probe_ids];train_score=love_score(e.embeddings(probe),probe)
    chosen=json.loads((P/'training_generalization_gap.json').read_text())
    assert abs(train_score['auc']-chosen['train']['auc'])<1e-6
    dump(P/'verification.json',{'independent_inference_max_abs_error':error,'reloaded_validation_auc_error':val_error,
        'train_validation_test_poems_disjoint':True,'frozen_base_unchanged':manifest['base_unchanged'],
        'finite_unit_vectors':True,'propertius_excluded_from_finetuning_and_selection':True,'adapter_sha256':lock['adapter_sha256']})
    print('RESULTS',json.dumps({n:{'known_love':s['known_love_elegy']['auc'],'proper_query':s['propertius_query']['auc'],
        'proper_legacy':s['legacy']['stratum_auc']['elegiac:Propertius']} for n,s in scores.items()}),flush=True)

if __name__=='__main__':main()
