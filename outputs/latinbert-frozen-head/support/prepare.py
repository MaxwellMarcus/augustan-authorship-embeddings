"""Freeze a paired, three-fold, three-seed sampler comparison before any training."""
from model_utils import *
WORK=ROOT/'work/latinbert-topic-transfer'
FOLDS=['Propertius','Tibullus','Ovid']
SEEDS=[20261120,20261121,20261122]

def eligible_love(r):
    return r['meter']=='elegiac' and (r['author'] in ('Tibullus','Propertius') or (r['author']=='Ovid' and r['work']=='Amores'))

def fold_rows(held):
    fold={r['pair_id']:r for r in loadrows(C/f'fold_without_{held.lower()}.jsonl')}
    rows=loadrows(C/'training_pool.jsonl')
    for r in rows:r['split']=fold[r['id']]['split']
    splits={s:[r for r in rows if r['split']==s] for s in ['train','validation','known_author_test','unknown_author_test']}
    assert all(r['author']!=held for r in splits['train']+splits['validation'])
    groups=[{r['cv_group'] for r in rs} for rs in splits.values()]
    assert all(groups[i].isdisjoint(groups[j]) for i in range(len(groups)) for j in range(i))
    return rows,splits

class ContentEncoder(Encoder):
    def encode(self,row,rng=None):
        ids,types,weights=[self.tok.cls_token_id],[0],[0.]
        for typ,line in enumerate(row['model_text'].split('\n')):
            for word in line.split():
                if word not in self.cache:self.cache[word]=self.tok.encode(word,add_special_tokens=False)
                sub=self.cache[word];ids+=sub;types +=[typ]*len(sub)
                weights +=[0. if word in FUNCTION or word=='nomen' else 1./len(sub)]*len(sub)
            ids.append(self.tok.sep_token_id);types.append(typ);weights.append(0.)
        # Content-free inputs use ordinary pooling, explicitly counted by audit.
        if not sum(weights):return super().encode(row)
        assert len(ids)<=96
        return ids,types,weights

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--cache-only',action='store_true');args=ap.parse_args()
    if not args.cache_only:assert not (P/'experiment_plan.json').exists()
    plan={'folds':FOLDS,'seeds':SEEDS,'samplers':['control','topic_controlled'],'runs':18,
        'updates':900,'lr':1e-4,'warmup':100,'cosine_horizon':2400,'weight_decay':.05,
        'rank':16,'alpha':32,'lora_dropout':.15,'layers':[4,5,6,7,8,9,10,11],'targets':['query','value'],
        'microbatch':24,'accumulation':2,'mask_probability':.25,'loss':'Same supervised contrastive loss, temperature .1; all same-poem comparisons excluded',
        'checkpoint_policy':'Exactly update 900 for every run, fixed before training; no author-test or development checkpoint selection',
        'initialization':'Fresh untouched LatinBERT and identical adapter initialization within each paired seed',
        'content_proxy':'Frozen LatinBERT contextual embeddings pooled over non-function words; no content encoder fine-tuning. May contain style as well as topic.',
        'topic_sampling':'Alternate which author supplies four topic-diverse seed poems; greedy farthest-quartile poem choices, prefer different work when available. Match distinct opposing poems from their top four content-similar choices. Pick three length-preferred seed couplets and three content-matched opposing couplets. Same author/meter schedule and batch size as control.',
        'mining_scope':'Training poems only within each fold; cache contains union of training IDs from the three folds but every sampler filters to its own train split',
        'evaluation':'Fixed samples of eligible love elegy; held-out-author query AUC with cross-poem positives, meter and +/-2-word matching, equal candidate-poem and anchor-poem weights. Macro across 3 held-out authors; seeds reported individually.',
        'length_evaluation':'Non-overlapping blocks of 1, 2, or 3 adjacent couplets in the same poem/document; normalized mean of individual embeddings; +/-2 words per couplet matching. For comparison across lengths also use only poems with >=3 eligible adjacent couplets.',
        'primary_comparison':'Paired topic-controlled minus control at update 900; must show consistent author-level gains and outperform frozen base before recommending disputed attribution',
        'interpretation':'Exploratory rotating-author comparison, not independent confirmation; Propertius previously inspected. Folds share training material and are not independent samples.',
        'book_III_used':False,'Grattius_used':False,
        'model_utils_sha256':digest(P/'model_utils.py'),'corpus_sha256':digest(C/'training_pool.jsonl'),
        'fold_sha256':{h:digest(C/f'fold_without_{h.lower()}.jsonl') for h in FOLDS}}
    if args.cache_only:
        saved=json.loads((P/'experiment_plan.json').read_text())
        assert saved['corpus_sha256']==plan['corpus_sha256'] and saved['fold_sha256']==plan['fold_sha256']
    else:dump(P/'experiment_plan.json',plan)
    union={};designs={}
    for held in FOLDS:
        rows,splits=fold_rows(held)
        union.update({r['id']:r for r in splits['train']})
        # Fixed train/development probes: up to four couplets per love-elegy poem.
        probes={}
        for split in ('train','validation'):
            rng=random.Random(1719);groups=collections.defaultdict(list)
            for r in splits[split]:
                if eligible_love(r):groups[r['cv_group']].append(r)
            chosen=[]
            for g in sorted(groups):chosen.extend(rng.sample(groups[g],min(4,len(groups[g]))))
            probes[split]=[r['id'] for r in chosen]
        designs[held]={'training_probe_ids':probes['train'],'validation_probe_ids':probes['validation'],
            'train_count':len(splits['train']),'training_authors':sorted({r['author'] for r in splits['train']})}
    if args.cache_only:assert json.loads((P/'probe_designs.json').read_text())==designs
    else:dump(P/'probe_designs.json',designs)
    torch.set_num_threads(2);torch.manual_seed(123)
    e=ContentEncoder('intermediate');rows=[union[k] for k in sorted(union)]
    with e.model.disable_adapter():vec=e.embeddings(rows)
    assert np.isfinite(vec).all()
    np.savez_compressed(WORK/'content_cache.npz',ids=np.array([r['id'] for r in rows]),vectors=vec)
    dump(WORK/'rebuilt_cache_manifest.json' if args.cache_only else P/'content_cache_manifest.json',{'rows':len(rows),'base_sha256':digest(BASE/'model.safetensors'),
        'cache_sha256':digest(WORK/'content_cache.npz'),'base_frozen':True,
        'content_free_inputs_using_ordinary_pooling':sum(not any(w not in FUNCTION and w!='nomen' for w in r['model_text'].split()) for r in rows)})
    print('PREPARED',len(rows),'training-union content vectors',flush=True)

if __name__=='__main__':main()
