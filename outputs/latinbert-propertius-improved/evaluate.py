"""Lock development-only selection, then evaluate without changing any models.

Run after all three training trials finish. Existing Propertius test has been
inspected in the first experiment; all new results are exploratory.
"""
import collections, json, random, shutil
from pathlib import Path
import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModel
from train import P, ROOT, C, BASE, OLD, Encoder, loadrows, dump, digest
from train import legacy_score, love_score, query_score, training_rows, validation_rows

def bootstrap_anchor_delta(base, new, seed=909, draws=5000):
    """Conditional on fixed reference bank; resample anchor poems, not couplets.

    This does not capture uncertainty in the reference bank, model training,
    or the historical authorship labels.
    """
    common = sorted(set(base['poems']) & set(new['poems']))
    delta = np.array([new['poems'][g]['auc'] - base['poems'][g]['auc'] for g in common])
    rng = np.random.default_rng(seed)
    bs = delta[rng.integers(len(delta), size=(draws,len(delta)))].mean(1)
    return {'mean_delta':float(delta.mean()), 'conditional_95_percent_interval':np.quantile(bs,[.025,.975]).tolist(),
            'anchor_poems':len(common), 'resamples':draws,
            'limitation':'Anchor-poem bootstrap conditional on fixed reference passages. References are shared; this is not a full independent-sample confidence interval.'}

def diagnostics(z, rows):
    sim=z@z.T
    result={}
    for a in sorted({r['author'] for r in rows}):
        same=[]; other=[]
        for i,r in enumerate(rows):
            if r['author']!=a: continue
            for j,s in enumerate(rows):
                if s['meter']!=r['meter'] or s['cv_group']==r['cv_group']: continue
                (same if s['author']==a else other).append(float(sim[i,j]))
        result[a]={'same_author_mean':float(np.mean(same)), 'different_author_mean':float(np.mean(other)),
                   'difference':float(np.mean(same)-np.mean(other))}
    return result

def main():
    torch.set_num_threads(2)
    names=['long_control','larger_adapter','margin_elegy']
    manifests={n:json.loads((P/n/'manifest.json').read_text()) for n in names}
    assert all(m['status']=='complete' for m in manifests.values())
    winner=max(names,key=lambda n:manifests[n]['selected_validation_auc'])
    lock={'winner':winner,'selected_step':manifests[winner]['selected_step'],
          'selection_metric':'Validation love-elegy query AUC',
          'candidates':{n:{'step':m['selected_step'],'validation_auc':m['selected_validation_auc']} for n,m in manifests.items()},
          'test_status':'No new test embeddings evaluated at time of this lock. Propertius was inspected in the earlier pilot; subsequent evaluation is exploratory.',
          'adapter_sha256':digest(P/winner/'best_adapter/adapter_model.safetensors')}
    lock_path=P/'selection_locked.json'
    if lock_path.exists():
        existing=json.loads(lock_path.read_text())
        assert existing==lock,'Refusing to reopen selection after a test evaluation.'
        lock=existing
    else:
        dump(lock_path,lock)
    print('SELECTION_LOCKED',json.dumps(lock),flush=True)
    shutil.copytree(P/winner/'best_adapter',P/'best_adapter',dirs_exist_ok=True)
    # Test data are loaded only after the global selection lock above.
    corpus={r['id']:r for r in loadrows(C/'training_pool.jsonl')}
    fold={f['pair_id']:f for f in loadrows(C/'fold_without_propertius.jsonl')}
    design=json.loads((OLD/'test_design.json').read_text())
    test=[corpus[x] for x in design['ids']]
    assert all(fold[r['id']]['split'] in ('known_author_test','unknown_author_test') for r in test)
    assert all(fold[r['id']]['split']=='unknown_author_test' for r in test if r['author']=='Propertius')
    dump(P/'test_design.json',{'ids':design['ids'],'legacy_comparisons':design['comparisons'],
         'proper_query_negatives':'Amores and Tibullus only, same meter, +/-2 words, other poems',
         'proper_query_weights':'Equal candidate poems within each label; equal anchor poems. Also report each negative author separately.'})
    e=Encoder(winner)
    with e.model.disable_adapter():
        base=e.embeddings(test)
    vectors={'base':base}
    adapters={'original_600':OLD/'best_adapter',
              **{name:P/name/'best_adapter' for name in names}}
    # Reuse one frozen base model at a time; no concurrent model copies on MPS.
    # Load the already-selected winner last for the independent inference check.
    for name in sorted(adapters,key=lambda name:name==winner):
        adapter=adapters[name]
        base_model=e.model.unload()
        e.model=PeftModel.from_pretrained(base_model,str(adapter),is_trainable=False).to(e.device).eval()
        vectors[name]=e.embeddings(test)
        print('EMBEDDED',name,len(test),flush=True)
    vectors['selected']=vectors[winner]
    proper_idx=[i for i,r in enumerate(test) if r['author'] in ('Propertius','Tibullus') or (r['author']=='Ovid' and r['work']=='Amores')]
    scores={}
    for name,z in vectors.items():
        assert np.isfinite(z).all()
        assert np.max(np.abs(np.linalg.norm(z,axis=1)-1))<1e-5
        individual={}
        for negative in ('Ovid','Tibullus'):
            idx=[i for i in proper_idx if test[i]['author'] in ('Propertius',negative)]
            individual[negative]=query_score(z,test,idx,'Propertius')
        scores[name]={'legacy':legacy_score(z,design['comparisons']),
                      'known_love_elegy':love_score(z,test),
                      'propertius_query':query_score(z,test,proper_idx,'Propertius'),
                      'propertius_by_negative_author':individual,
                      'cosine_diagnostics':diagnostics(z,test)}
    results={'selection':lock,'models':scores,
             'selected_vs_base_propertius':bootstrap_anchor_delta(scores['base']['propertius_query'],scores['selected']['propertius_query']),
             'selected_vs_original_propertius':bootstrap_anchor_delta(scores['original_600']['propertius_query'],scores['selected']['propertius_query']),
             'interpretation':'Exploratory verification AUC, not authorship probabilities or evidence for a particular historical attribution. No Book III inference performed.'}
    dump(P/'test_results.json',results)
    np.savez_compressed(P/'test_embeddings.npz',ids=np.array(design['ids']),authors=np.array([r['author'] for r in test]),
        works=np.array([r['work'] for r in test]),groups=np.array([r['cv_group'] for r in test]),**vectors)
    # Independent public inference path must reproduce exported vectors.
    from embed import encode_rows
    reloaded=encode_rows(test[:24],e.tok,e.model,e.device,batch_size=24)
    error=float(np.max(np.abs(reloaded-vectors['selected'][:24])))
    assert error<1e-6,error
    trainrows,splits=training_rows(); val,old,love=validation_rows(splits,trainrows)
    selected_val=love_score(e.embeddings(val),val,love)
    selection_error=abs(selected_val['auc']-manifests[winner]['selected_validation_auc'])
    assert selection_error<1e-6,selection_error
    # A training/development gap is a diagnosis, never a selection criterion.
    rng=random.Random(3112); groups=collections.defaultdict(list)
    for row in splits['train']:
        if row['author']=='Tibullus' or (row['author']=='Ovid' and row['work']=='Amores'):
            groups[row['cv_group']].append(row)
    probe=[]
    for g in sorted(groups):
        probe.extend(rng.sample(groups[g],min(12,len(groups[g]))))
    train_score=love_score(e.embeddings(probe),probe)
    dump(P/'training_generalization_gap.json',{'train':train_score,'validation':selected_val,
        'train_minus_validation':train_score['auc']-selected_val['auc'],
        'training_probe_ids':[r['id'] for r in probe],
        'caveat':'A descriptive comparison with different poem samples, not an independent causal estimate of memorization.'})
    # Historical adapter's score on the new validation design, reported only as
    # context; never used to reopen the already-locked model selection.
    base_model=e.model.unload()
    e.model=PeftModel.from_pretrained(base_model,str(OLD/'best_adapter'),is_trainable=False).to(e.device).eval()
    old_val=e.embeddings(val)
    dump(P/'original_on_new_validation.json',{'love_elegy':love_score(old_val,val,love),'legacy':legacy_score(old_val,old['comparisons'])})
    dump(P/'verification.json',{'finite_unit_vectors':True,'standalone_inference_max_abs_error':error,
        'reloaded_checkpoint_validation_auc_error':selection_error,
        'selected_adapter_sha256':digest(P/'best_adapter/adapter_model.safetensors'),
        'frozen_base_unchanged_all_trials':all(m['base_unchanged'] for m in manifests.values()),
        'train_validation_poem_groups_disjoint':True,'test_separate':True,'propertius_excluded_from_training_and_selection':True})
    print('COMPLETE',json.dumps({n:{'legacy_propertius':s['legacy']['stratum_auc']['elegiac:Propertius'],
        'query_propertius':s['propertius_query']['auc'],'known_love':s['known_love_elegy']['auc']} for n,s in scores.items()}),flush=True)

if __name__=='__main__':main()
