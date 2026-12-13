"""Controlled LatinBERT authorship experiments. Run from any directory.

Training never loads Propertius or known-author test texts. See experiment_plan.json.
python train.py --trial long_control
python train.py --trial larger_adapter
python train.py --trial margin_elegy
"""
import os
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ.setdefault('PYTORCH_MPS_HIGH_WATERMARK_RATIO', '0.65')
os.environ.setdefault('PYTORCH_MPS_LOW_WATERMARK_RATIO', '0.45')
import argparse, collections, hashlib, json, math, random, time, warnings
from pathlib import Path
import numpy as np
import psutil
import torch
from transformers import AutoModel, PreTrainedTokenizerFast
from peft import LoraConfig, get_peft_model
from sklearn.metrics import roc_auc_score

warnings.filterwarnings('ignore', message='.*encoder_attention_mask.*')
P = Path(__file__).resolve().parent
ROOT = P.parent.parent
C = ROOT / 'outputs/augustan-poetry-corpus'
BASE = ROOT / 'work/model'
OLD = ROOT / 'outputs/latinbert-propertius-heldout'
SEED = 20261118
FUNCTION = set((P / 'function_words.txt').read_text().split())

def loadrows(path):
    return [json.loads(x) for x in path.read_text().splitlines()]

def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def training_rows():
    fold = [f for f in loadrows(C / 'fold_without_propertius.jsonl')
            if f['split'] in ('train', 'validation')]
    allowed = {f['pair_id']: f for f in fold}
    # Iterate the corpus but retain only authorized training/development texts.
    rows = {}
    for line in (C / 'training_pool.jsonl').open():
        r = json.loads(line)
        if r['id'] in allowed:
            r['split'] = allowed[r['id']]['split']
            rows[r['id']] = r
    splits = {s: [r for r in rows.values() if r['split'] == s]
              for s in ('train', 'validation')}
    assert all(r['author'] != 'Propertius' for r in rows.values())
    assert {r['cv_group'] for r in splits['train']}.isdisjoint(
        r['cv_group'] for r in splits['validation'])
    assert len(rows) == len(allowed)
    return rows, splits

def validation_rows(splits, rows):
    old = json.loads((OLD / 'validation_design.json').read_text())
    ids = list(old['ids'])
    rng = random.Random(741091)
    groups = collections.defaultdict(list)
    for r in splits['validation']:
        if r['author'] == 'Tibullus' or (r['author'] == 'Ovid' and r['work'] == 'Amores'):
            groups[r['cv_group']].append(r)
    # Up to 24 non-overlapping couplets per poem, fixed before any new training.
    love_ids = []
    for g in sorted(groups):
        rs = sorted(groups[g], key=lambda r: r['id'])
        love_ids.extend(r['id'] for r in rng.sample(rs, min(24, len(rs))))
    ids.extend(x for x in love_ids if x not in ids)
    selected = [rows[x] for x in ids]
    return selected, old, set(love_ids)

def legacy_score(vec, comparisons):
    strata = collections.defaultdict(list)
    for i, j, label, key in comparisons:
        strata[key].append((label, float(vec[i] @ vec[j])))
    auc = {k: float(roc_auc_score([x[0] for x in ls], [x[1] for x in ls]))
           for k, ls in strata.items()}
    return {'macro_auc': float(np.mean(list(auc.values()))), 'stratum_auc': auc,
            'elegy_auc': float(np.mean([v for k, v in auc.items() if k.startswith('elegiac:')]))}

def love_score(vec, rows, allowed_ids=None):
    """Per-query cross-poem verification AUC, equal poem and author weights.

    Positives and negatives both have the anchor's meter and +/-2 words.
    All candidates used; no fallback to unmatched lengths. Each candidate poem
    has equal total weight within its label. Only Amores and Tibullus elegies.
    """
    idx = [i for i, r in enumerate(rows)
           if (allowed_ids is None or r['id'] in allowed_ids)
           and (r['author'] == 'Tibullus' or (r['author'] == 'Ovid' and r['work'] == 'Amores'))]
    return query_score(vec, rows, idx)

def query_score(vec, rows, idx, anchor_author=None):
    sim = vec @ vec.T
    groups = collections.defaultdict(list)
    skipped = 0
    for i in idx:
        a = rows[i]
        if anchor_author is not None and a['author'] != anchor_author:
            continue
        candidates = [j for j in idx if rows[j]['cv_group'] != a['cv_group']
                      and rows[j]['meter'] == a['meter']
                      and abs(len(rows[j]['model_text'].split()) - len(a['model_text'].split())) <= 2]
        y = [int(rows[j]['author'] == a['author']) for j in candidates]
        if len(set(y)) != 2:
            skipped += 1
            continue
        counts = collections.Counter((lab, rows[j]['cv_group']) for lab, j in zip(y, candidates))
        weights = [1 / counts[(lab, rows[j]['cv_group'])] for lab, j in zip(y, candidates)]
        value = roc_auc_score(y, sim[i, candidates], sample_weight=weights)
        groups[(a['author'], a['cv_group'])].append(float(value))
    per_author = collections.defaultdict(list)
    per_poem = {}
    for (author, group), values in groups.items():
        mean = float(np.mean(values))
        per_author[author].append(mean)
        per_poem[group] = {'author': author, 'auc': mean, 'queries': len(values)}
    result = {a: float(np.mean(v)) for a, v in per_author.items()}
    return {'auc': float(np.mean(list(result.values()))) if result else None,
            'author_auc': result, 'poems': per_poem, 'skipped_queries': skipped}

class Encoder:
    def __init__(self, trial):
        self.device = 'mps' if torch.backends.mps.is_available() else 'cpu'
        if self.device == 'mps':
            torch.mps.set_per_process_memory_fraction(.65)
        self.tok = PreTrainedTokenizerFast.from_pretrained(BASE, local_files_only=True)
        self.cache = {}
        model = AutoModel.from_pretrained(BASE, torch_dtype=torch.float16 if self.device == 'mps' else torch.float32,
                                          local_files_only=True)
        if trial == 'long_control':
            config = LoraConfig(r=8, lora_alpha=16, lora_dropout=.05,
                                target_modules=['query', 'value'], layers_to_transform=[8, 9, 10, 11], bias='none')
        else:
            config = LoraConfig(r=16, lora_alpha=32, lora_dropout=.05,
                target_modules=r'.*encoder\.layer\.\d+\.(attention\.self\.(query|key|value)|attention\.output\.dense|intermediate\.dense|output\.dense)',
                bias='none')
        self.model = get_peft_model(model, config).to(self.device)
        self.trainable = [p for p in self.model.parameters() if p.requires_grad]
        assert all('lora_' in n for n, p in self.model.named_parameters() if p.requires_grad)

    def encode(self, row, rng=None):
        ids, types, weights = [self.tok.cls_token_id], [0], [0.]
        lines = row['model_text'].split('\n')
        assert len(lines) == 2
        for typ, line in enumerate(lines):
            for word in line.split():
                if word not in self.cache:
                    self.cache[word] = self.tok.encode(word, add_special_tokens=False)
                sub = ([self.tok.mask_token_id] if rng and word not in FUNCTION and rng.random() < .25
                       else self.cache[word])
                ids += sub
                types += [typ] * len(sub)
                weights += [1. / len(sub)] * len(sub)
            ids.append(self.tok.sep_token_id)
            types.append(typ)
            weights.append(0.)
        assert len(ids) <= 96
        return ids, types, weights

    def batch(self, rows, rng=None):
        enc = [self.encode(r, rng) for r in rows]
        length = 8 * math.ceil(max(len(x[0]) for x in enc) / 8)
        ids, types, masks, weights = [], [], [], []
        for x, t, w in enc:
            n = length - len(x)
            ids.append(x + [self.tok.pad_token_id] * n)
            types.append(t + [0] * n)
            masks.append([1] * len(x) + [0] * n)
            weights.append(w + [0.] * n)
        inputs = {k: torch.tensor(v, device=self.device) for k, v in
                  [('input_ids', ids), ('token_type_ids', types), ('attention_mask', masks)]}
        w = torch.tensor(weights, device=self.device, dtype=torch.float32)
        h = self.model(**inputs).last_hidden_state.float()
        return torch.nn.functional.normalize((h * w[:, :, None]).sum(1) / w.sum(1, keepdim=True), dim=-1)

    @torch.no_grad()
    def embeddings(self, rows):
        self.model.eval()
        return np.concatenate([self.batch(rows[i:i+24]).cpu().numpy() for i in range(0, len(rows), 24)])

    def frozen_digest(self):
        h = hashlib.sha256()
        for n, p in self.model.named_parameters():
            if not p.requires_grad:
                h.update(n.encode())
                h.update(p.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

def loss_fn(z, labels, group_ids, margin=False):
    same_group = group_ids[:, None] == group_ids[None, :]
    positive = (labels[:, None] == labels[None, :]) & ~same_group
    negative = labels[:, None] != labels[None, :]
    assert positive.any(1).all() and negative.any(1).all()
    cosine = z @ z.T
    if margin:
        # Each query must rank a cross-poem positive above a same-meter negative
        # by 0.10 cosine units. Satisfied triplets contribute zero, preserving
        # within-author variation instead of pulling every positive to a point.
        mask = positive[:, :, None] & negative[:, None, :]
        losses = torch.relu(.10 - cosine[:, :, None] + cosine[:, None, :])
        return losses.masked_select(mask).mean()
    logits = (cosine / .1).masked_fill(same_group, -1e4)
    logp = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    return -(logp * positive).sum(1).div(positive.sum(1)).mean()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trial', choices=['long_control', 'larger_adapter', 'margin_elegy'], required=True)
    ap.add_argument('--steps', type=int, default=6000)
    ap.add_argument('--max-minutes', type=float, default=45)
    args = ap.parse_args()
    out = P / args.trial
    out.mkdir(exist_ok=True)
    if (out / 'manifest.json').exists():
        raise RuntimeError('Refusing to overwrite an experiment; use a new directory/version.')
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.set_num_threads(2)
    rows, splits = training_rows()
    val, old, love_ids = validation_rows(splits, rows)
    dump(out / 'validation_design.json', {'ids': [r['id'] for r in val], 'love_ids': sorted(love_ids),
         'legacy_comparisons': old['comparisons'], 'selection': 'Love-elegy query AUC, equal author and poem weights'})
    e = Encoder(args.trial)
    frozen = e.frozen_digest()
    ntrain = sum(p.numel() for p in e.trainable)
    micro = 8 if args.trial == 'long_control' else 24
    manifest = {'status': 'running', 'trial': args.trial, 'seed': SEED, 'steps_max': args.steps,
        'device': e.device, 'trainable_parameters': ntrain, 'microbatch': micro, 'accumulation': 2,
        'base_weight_dtype': str(next(p for p in e.model.parameters() if not p.requires_grad).dtype),
        'adapter_dtype': str(e.trainable[0].dtype), 'quantization': 'none',
        'base_sha256': digest(BASE / 'model.safetensors'), 'corpus_sha256': digest(C / 'training_pool.jsonl'),
        'fold_sha256': digest(C / 'fold_without_propertius.jsonl'),
        'selection': 'Maximum validation love-elegy query AUC; baseline eligible; earliest exact tie wins',
        'mask_probability': .25, 'loss': 'cosine triplet margin 0.10' if args.trial == 'margin_elegy' else 'supervised contrastive temperature 0.10',
        'learning_rate': 2e-4 if args.trial == 'long_control' else 1e-4, 'warmup': 30 if args.trial == 'long_control' else 150,
        'training_split_counts': {k: len(v) for k, v in splits.items()}, 'propertius_used': False,
        'known_test_used': False, 'target_book_III_used': False,
        'machine_memory_GB': psutil.virtual_memory().total / 1e9,
        'available_memory_start_GB': psutil.virtual_memory().available / 1e9}
    dump(out / 'manifest.json', manifest)
    print('MANIFEST', json.dumps(manifest), flush=True)
    def evaluate():
        z = e.embeddings(val)
        return {'love_elegy': love_score(z, val, love_ids), 'legacy': legacy_score(z, old['comparisons'])}
    baseline = evaluate()
    dump(out / 'baseline_validation.json', baseline)
    best = baseline['love_elegy']['auc']; beststep = 0; stale = 0
    e.model.save_pretrained(out / 'best_adapter', safe_serialization=True)
    banks = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    for r in splits['train']:
        banks[r['meter']][r['author']][r['cv_group']].append(r)
        if r['author'] == 'Tibullus' or (r['author'] == 'Ovid' and r['work'] == 'Amores'):
            banks['love'][r['author']][r['cv_group']].append(r)
    rng = random.Random(SEED + 2)
    def sample(kind, iteration):
        authors = sorted(banks[kind])
        pairs = [(a,b) for i,a in enumerate(authors) for b in authors[i+1:]]
        aa = pairs[iteration % len(pairs)]
        selected, labels, gs = [], [], []
        target = rng.randint(10,17)
        for label, author in enumerate(aa):
            bank = banks[kind][author]
            for group_number, g in enumerate(rng.sample(sorted(bank),4)):
                near = [r for r in bank[g] if abs(len(r['model_text'].split()) - target) <= 2]
                pool = near or bank[g]
                # Preserve the exact original sampler's random calls in the control.
                if micro == 8:
                    chosen = [rng.choice(pool)]
                else:
                    chosen = rng.sample(pool, min(3,len(pool)))
                    if len(chosen)<3:
                        more = [r for r in bank[g] if r not in chosen]
                        chosen += rng.sample(more,min(3-len(chosen),len(more)))
                    while len(chosen)<3:
                        chosen.append(rng.choice(bank[g]))
                selected.extend(chosen); labels.extend([label]*len(chosen)); gs.extend([label*4+group_number]*len(chosen))
        return selected, torch.tensor(labels,device=e.device), torch.tensor(gs,device=e.device)
    optim = torch.optim.AdamW(e.trainable, lr=manifest['learning_rate'], weight_decay=.01)
    start = time.time(); unique=set(); history=[]; peak=0.; stop='step_limit'; step=0; exposures=0
    for step in range(1,args.steps+1):
        if time.time()-start > args.max_minutes*60:
            stop='time_limit'; break
        if psutil.virtual_memory().available < 1e9:
            stop='system_available_memory_below_1GB'; break
        e.model.train()
        e.model.base_model.model.embeddings.eval()
        if args.trial == 'long_control':
            for layer in e.model.base_model.model.encoder.layer[:8]: layer.eval()
        warmup=manifest['warmup']
        lr=manifest['learning_rate']*(step/warmup if step<=warmup else .5*(1+math.cos(math.pi*(step-warmup)/max(1,args.steps-warmup))))
        for pg in optim.param_groups: pg['lr']=lr
        optim.zero_grad(set_to_none=True); lossvalue=0.
        if args.trial == 'margin_elegy':
            # Over four updates: 50% love elegy, 25% broad elegy, 25% hexameter.
            kinds = ['love', 'elegiac' if step%2 else 'hexameter']
        else:
            kinds = ['elegiac','hexameter']
        for kind in kinds:
            batch, labels, gs = sample(kind, step-1)
            unique.update(r['id'] for r in batch); exposures += len(batch)
            loss=loss_fn(e.batch(batch,rng),labels,gs,args.trial=='margin_elegy')/2
            assert torch.isfinite(loss), (step,'loss')
            loss.backward(); lossvalue += float(loss.detach())
        norm=torch.nn.utils.clip_grad_norm_(e.trainable,1.)
        assert torch.isfinite(norm), (step,'gradient')
        optim.step()
        if step%50==0:
            memory=torch.mps.driver_allocated_memory()/1e9 if e.device=='mps' else 0.
            peak=max(peak,memory)
            log={'step':step,'loss':lossvalue,'lr':lr,'seconds':time.time()-start,'mps_driver_GB':memory,
                 'rss_GB':psutil.Process().memory_info().rss/1e9,'available_system_GB':psutil.virtual_memory().available/1e9}
            with (out/'training_log.jsonl').open('a') as f: f.write(json.dumps(log)+'\n')
            dump(out/'status.json',{'status':'training',**log,'best_step':beststep})
            print('TRAIN',json.dumps(log),flush=True)
        if step%500==0 or step in (600,args.steps):
            metric=evaluate(); metric['step']=step
            history.append(metric); dump(out/'validation_history.json',history)
            value=metric['love_elegy']['auc']
            if value>best+1e-6:
                best=value; beststep=step; stale=0
                e.model.save_pretrained(out/'best_adapter',safe_serialization=True)
            else: stale+=1
            e.model.save_pretrained(out/'last_adapter',safe_serialization=True)
            print('VALIDATION',step,json.dumps({'love_elegy_auc':value,'legacy':metric['legacy'],'best_step':beststep}),flush=True)
            if args.trial!='long_control' and step>=2500 and stale>=4:
                stop='validation_plateau'; break
    e.model.save_pretrained(out/'last_adapter',safe_serialization=True)
    assert e.frozen_digest()==frozen,'Frozen base weights changed'
    manifest.update(status='complete',completed_steps=step if stop not in ['time_limit','system_available_memory_below_1GB'] else step-1,
                    selected_step=beststep,selected_validation_auc=best,stop_reason=stop,
                    training_seconds=time.time()-start,peak_observed_mps_driver_GB=peak,
                    unique_training_pairs_seen=len(unique),passage_exposures=exposures,base_unchanged=True)
    dump(out/'manifest.json',manifest); dump(out/'status.json',manifest)
    print('COMPLETE',json.dumps(manifest),flush=True)

if __name__=='__main__':
    main()
