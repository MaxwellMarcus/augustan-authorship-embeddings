"""Model and metric helpers, adapted from the preceding experiment; fixed data and scoring.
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
        config = LoraConfig(r=16, lora_alpha=32, lora_dropout=.15,
                            target_modules=['query', 'value'], layers_to_transform=[4,5,6,7,8,9,10,11], bias='none')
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
