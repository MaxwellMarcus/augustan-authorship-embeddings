"""One preregistered regularized run; no test texts or test metrics used here."""
from model_utils import *
import shutil
WORK=ROOT/'work/latinbert-intermediate'

def main():
    assert not (P/'experiment_plan.json').exists(), 'Refusing to overwrite a run'
    plan={'seed':20261119,'initialization':'Untouched LatinBERT; no previous trained adapter',
          'rank':16,'alpha':32,'layers':[4,5,6,7,8,9,10,11],'targets':['query','value'],
          'lora_dropout':.15,'weight_decay':.05,'lr':1e-4,'warmup_steps':100,
          'max_updates':2400,'validation_interval':100,'patience_checks':4,
          'minimum_improvement_for_patience':.003,'first_stop_eligible_update':500,
          'selection':'Earliest evaluated checkpoint within 0.005 AUC of the highest validation love-elegy AUC; baseline eligible',
          'selection_tolerance':.005,'mask_probability':.25,'temperature':.10,
          'microbatch':24,'accumulation':2,'meter_mix':'50% elegiac, 50% hexameter',
          'sampling':'2 authors, 4 distinct poems each, three couplets per poem, preferentially length-matched; identical larger-adapter sampler',
          'training_probe':'Identical saved training probe from previous experiment; diagnostic only',
          'validation':'Identical poem-held-out development sample and query AUC as previous experiment',
          'propertius_used_for_training_or_selection':False,'book_III_used':False,
          'interpretation':'Bundled regularization experiment, not an isolated causal ablation. Propertius test is exploratory after prior inspection.',
          'frozen_base_precision':'float16 on MPS; float32 adapters; no integer quantization',
          'source_helpers_sha256':digest(P/'model_utils.py'),
          'corpus_sha256':digest(C/'training_pool.jsonl'),'fold_sha256':digest(C/'fold_without_propertius.jsonl')}
    dump(P/'experiment_plan.json',plan)
    random.seed(plan['seed']);np.random.seed(plan['seed']);torch.manual_seed(plan['seed']);torch.set_num_threads(2)
    rows,splits=training_rows(); val,old,love_ids=validation_rows(splits,rows)
    prior=json.loads((ROOT/'outputs/latinbert-propertius-improved/training_generalization_gap.json').read_text())
    probe=[rows[x] for x in prior['training_probe_ids']]
    assert all(r['split']=='train' for r in probe)
    dump(P/'validation_design.json',{'ids':[r['id'] for r in val],'love_ids':sorted(love_ids),'training_probe_ids':[r['id'] for r in probe]})
    e=Encoder('regularized'); frozen=e.frozen_digest()
    manifest={'status':'training','trainable_parameters':sum(p.numel() for p in e.trainable),'device':e.device,
              'base_sha256':digest(BASE/'model.safetensors'),'base_dtype':str(next(p for p in e.model.parameters() if not p.requires_grad).dtype),
              'adapter_dtype':str(e.trainable[0].dtype),'available_memory_start_GB':psutil.virtual_memory().available/1e9}
    dump(P/'manifest.json',manifest)
    history=[];start=time.monotonic();peak=0
    def evaluate(step):
        train=love_score(e.embeddings(probe),probe)
        validation=love_score(e.embeddings(val),val,love_ids)
        result={'step':step,'train':train,'validation':validation,'train_minus_validation':train['auc']-validation['auc'],
                'seconds':time.monotonic()-start}
        history.append(result);dump(P/'validation_history.json',history)
        e.model.save_pretrained(WORK/f'checkpoint-{step}',safe_serialization=True)
        print('VALIDATION',json.dumps({k:v for k,v in result.items() if k not in ('train','validation')}|{'train_auc':train['auc'],'validation_auc':validation['auc']}),flush=True)
        return validation['auc']
    best=evaluate(0);patience_reference=best;stale=0
    banks=collections.defaultdict(lambda:collections.defaultdict(lambda:collections.defaultdict(list)))
    for r in splits['train']:banks[r['meter']][r['author']][r['cv_group']].append(r)
    rng=random.Random(plan['seed']+2);counts=collections.Counter();authorcounts=collections.Counter()
    def sample(kind,iteration):
        authors=sorted(banks[kind]);pairs=[(a,b) for i,a in enumerate(authors) for b in authors[i+1:]]
        selected=[];labels=[];gs=[];target=rng.randint(10,17)
        for label,author in enumerate(pairs[iteration%len(pairs)]):
            for j,g in enumerate(rng.sample(sorted(banks[kind][author]),4)):
                pool=banks[kind][author][g];near=[r for r in pool if abs(len(r['model_text'].split())-target)<=2]
                pool_near=near or pool
                chosen=rng.sample(pool_near,min(3,len(pool_near)))
                if len(chosen)<3:
                    more=[r for r in pool if r not in chosen]
                    chosen+=rng.sample(more,min(3-len(chosen),len(more)))
                while len(chosen)<3:chosen.append(rng.choice(pool))
                for row in chosen:
                    selected.append(row);labels.append(label);gs.append(label*4+j)
                    counts[row['id']]+=1;authorcounts[author]+=1
        return selected,torch.tensor(labels,device=e.device),torch.tensor(gs,device=e.device)
    opt=torch.optim.AdamW(e.trainable,lr=plan['lr'],weight_decay=plan['weight_decay'])
    stop='update_limit';completed=0
    for step in range(1,plan['max_updates']+1):
        if psutil.virtual_memory().available<1e9:stop='available_memory_below_1GB';break
        e.model.train();e.model.base_model.model.embeddings.eval()
        for layer in e.model.base_model.model.encoder.layer[:4]:layer.eval()
        warmup=plan['warmup_steps']
        factor=step/warmup if step<=warmup else .5*(1+math.cos(math.pi*(step-warmup)/(plan['max_updates']-warmup)))
        lr=plan['lr']*factor
        for pg in opt.param_groups:pg['lr']=lr
        opt.zero_grad(set_to_none=True);lossvalue=0.
        for kind in ('elegiac','hexameter'):
            batch,labels,gs=sample(kind,step-1);loss=loss_fn(e.batch(batch,rng),labels,gs)/2
            assert torch.isfinite(loss);loss.backward();lossvalue+=float(loss.detach())
        norm=torch.nn.utils.clip_grad_norm_(e.trainable,1.);assert torch.isfinite(norm);opt.step();completed=step
        if step%plan['validation_interval']==0:
            value=evaluate(step);best=max(best,value)
            memory=torch.mps.driver_allocated_memory()/1e9 if e.device=='mps' else 0.;peak=max(peak,memory)
            log={'step':step,'loss':lossvalue,'lr':lr,'mps_driver_GB':memory,'seconds':time.monotonic()-start,'passage_exposures':sum(counts.values())}
            with (P/'training_log.jsonl').open('a') as f:f.write(json.dumps(log)+'\n')
            if value>patience_reference+plan['minimum_improvement_for_patience']:patience_reference=value;stale=0
            else:stale+=1
            dump(P/'status.json',{'status':'training',**log,'validation_auc':value,'stale_checks':stale})
            if step>=plan['first_stop_eligible_update'] and stale>=plan['patience_checks']:stop='validation_plateau';break
    if completed!=history[-1]['step']:evaluate(completed)
    highest=max(h['validation']['auc'] for h in history)
    selected=next(h for h in history if h['validation']['auc']>=highest-plan['selection_tolerance'])
    shutil.copytree(WORK/f"checkpoint-{selected['step']}",P/'best_adapter')
    e.model.save_pretrained(P/'last_adapter',safe_serialization=True)
    assert e.frozen_digest()==frozen
    lock={'selected_step':selected['step'],'selected_validation_auc':selected['validation']['auc'],
          'highest_validation_auc':highest,'selection_rule':plan['selection'],
          'adapter_sha256':digest(P/'best_adapter/adapter_model.safetensors'),
          'new_test_evaluated':False,'propertius_used_for_selection':False}
    dump(P/'selection_locked.json',lock)
    manifest.update(status='complete',completed_updates=completed,stop_reason=stop,**lock,
                    peak_observed_mps_driver_GB=peak,training_seconds=time.monotonic()-start,base_unchanged=True,
                    passage_exposures=sum(counts.values()),unique_training_pairs_seen=len(counts),author_exposures=dict(authorcounts),
                    maximum_pair_repetitions=max(counts.values(),default=0))
    dump(P/'training_exposures.json',dict(counts));dump(P/'manifest.json',manifest);dump(P/'status.json',manifest)
    dump(P/'training_generalization_gap.json',selected)
    print('COMPLETE',json.dumps(manifest),flush=True)

if __name__=='__main__':main()
