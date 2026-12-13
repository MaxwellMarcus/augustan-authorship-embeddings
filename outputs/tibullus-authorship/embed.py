"""Run LatinBERT locally, with no author labels or external comparison texts."""
from pathlib import Path
import argparse, collections, hashlib, json, os, re, time
import numpy as np
import torch
from transformers import AutoModel, PreTrainedTokenizerFast

OUT=Path(__file__).resolve().parent
FUNCTION_WORDS=set('''a ab abs ad ante apud circa circum contra cum de e ex extra in inter intra ob per post prae praeter pro propter sine sub super supra trans
et ac atque aut uel seu siue sed at ast autem tamen uerum nam namque enim etenim ergo igitur itaque nec neque non ne ni nisi si sin ut uti quam quomodo quia quoniam quod dum donec quando quamquam quamuis licet quippe
ego me mei mihi nos nobis noster nostra nostrum nostri nostrae nostris nostros nostras nostram nostro
tu te tui tibi uos uobis tuus tua tuum tui tuae tuis tuos tuas tuam tuo uester uestra uestrum
se sui sibi suus sua suum suae suis suos suas suam suo
meus mea meum meae meis meos meas meam meo
is ea id eius ei eum eam eo eorum earum eis eos eas ii iis
hic haec hoc huius huic hunc hanc hos has his horum harum hac
ille illa illud illius illi illum illam illo illos illas illis illae
iste ista istud istius isti istum istam isto istis istos istas
ipse ipsa ipsum ipsius ipsi ipsam ipso ipsos ipsas ipsis ipsae
idem eadem eundem eandem eodem eidem eiusdem iidem isdem
qui quae quod quis quid quem quam cuius cui quo qua quibus quos quas quorum quarum
quicumque quaecumque quodcumque quemcumque quocumque quacumque cuiuscumque quibuscumque
quisquam quicquam quidquam cuiquam quemquam quaquam quisque quaeque quodque quidque quemque cuique quoque
aliquis aliquid aliquem alicui aliquo aliqua nullus nulla nullum nulli nullo ullus ulla ullum ulli ullo
alter altera alterum alius alia aliud alii alios alias alio alterius alteri aliisque
sum es est sumus estis sunt eram eras erat erant ero eris erit erimus eritis erunt sim sis sit simus sitis sint esse fui fuit fuere fuerunt fuisse fuerat foret fuerit
an num utrum utrique uterque utrumque uter utriusque ambo
iam nunc tunc tum sic ita tam tantum adeo etiam quidem modo quoque semper saepe umquam numquam nondum adhuc rursus iterum usque adhinc hinc inde ibi illic hic ubi unde quare cur quotiens totiens
magis minus plus potius satis paene prope longe bene male uix fere forte forsan forsitan frustra haud immo
o ah a heu ei en ecce aeque mecum tecum secum nobiscum uobiscum utcumque quandocumque quascumque'''.split())
# Preserve productive -que, but do not split lexical endings or closed-class compounds.
QUE_EXCEPTIONS=FUNCTION_WORDS|set('ubique unique usque denique undique utrinque utroque utrimque quinque propinque relinque torque'.split())
NAME_FORMS=set('lygdamus lygdami sulpicia sulpiciae tibullus tibullo tibulle cerinthe cerintho neaera neaerae messalla messallae'.split())

def units(token):
    w=token['norm']
    if w.endswith('que') and len(w)>4 and w not in QUE_EXCEPTIONS:
        return [(w[:-3],w[:-3] in FUNCTION_WORDS),('que',True)]
    return [(w,w in FUNCTION_WORDS)]

def annotate(poems, model_dir):
    import stanza
    nlp=stanza.Pipeline('la',dir=model_dir,processors='tokenize,pos',package='perseus',
                        tokenize_pretokenized=True, use_gpu=False,download_method=None,verbose=False)
    for p in poems:
        # Each sentence is four source verses. Boundaries never cross poems.
        groups=[]
        for start in range(0,len(p['lines']),4):
            groups.append([t for t in p['tokens'] if start<=t['line']<start+4])
        doc=nlp([[t['norm'] for t in g] for g in groups])
        assert len(doc.sentences)==len(groups)
        for group,sent in zip(groups,doc.sentences):
            assert len(group)==len(sent.words)
            for token,word in zip(group,sent.words):
                assert token['norm']==word.text
                token['upos']=word.upos
                token['feats']=word.feats or ''
                token['function']=token['norm'] in FUNCTION_WORDS
        print('Tagged',p['id'],flush=True)
    (OUT/'annotated_poems.json').write_text(json.dumps(poems,indent=2,ensure_ascii=False))

def run(args):
    torch.set_num_threads(4)
    torch.manual_seed(20261117)
    poems=json.loads((OUT/'poems.json').read_text())
    if (OUT/'annotated_poems.json').exists():
        poems=json.loads((OUT/'annotated_poems.json').read_text())
    else: annotate(poems,args.stanza)
    tokenizer=PreTrainedTokenizerFast.from_pretrained(args.model)
    model=AutoModel.from_pretrained(args.model).eval()
    device='mps' if torch.backends.mps.is_available() and not args.cpu else 'cpu'
    model.to(device)
    design=json.loads((OUT/'design.json').read_text())
    vocab_cache={}
    def encode(w):
        if w not in vocab_cache: vocab_cache[w]=tokenizer.encode(w,add_special_tokens=False)
        return vocab_cache[w]
    # Match documented full-text tokenizer behavior; reject corrupted word alignment.
    for p in poems:
        words=[u[0] for t in p['tokens'][:30] for u in units(t)]
        assert sum([encode(w) for w in words],[])==tokenizer.encode(' '.join(words),add_special_tokens=False)
    meta=[]; arrays={}; audit=[]; start_time=time.time()
    for bank,context,stride in [('c4',4,4),('c8',8,8),('sliding4',4,2)]:
        records=[]
        for pi,p in enumerate(poems):
            stop=len(p['lines'])-context+1 if bank=='sliding4' else len(p['lines'])
            for start in range(0,stop,stride):
                end=min(start+context,len(p['lines']))
                toks=[t for t in p['tokens'] if start<=t['line']<end]
                records.append({'poem':pi,'start':start,'end':end,'tokens':toks})
        views={v:{layer:[] for layer in design['layer_sets']} for v in design['views']}
        weights={v:[] for v in design['views']}
        for bi,rec in enumerate(records):
            us=[{'word':w,'func':f,'proper':t['upos']=='PROPN' or t['norm'] in NAME_FORMS}
                for t in rec['tokens'] for w,f in units(t)]
            encodings=[]; maps=[]; specs=[]
            # Reuse raw run for both all-word and function-position pooling.
            for variant,rep in [('raw',0),('mask50',0),('mask50',1),('mask50',2),('mask100',0)]:
                ids=[tokenizer.cls_token_id]; spans=[]
                rng=np.random.default_rng(20261117+context*100000+bi*10+rep)
                for u in us:
                    masked=not u['func'] and (variant=='mask100' or
                          (variant=='mask50' and (u['proper'] or rng.random()<0.5)))
                    sub=[tokenizer.mask_token_id] if masked else encode(u['word'])
                    spans.append((len(ids),len(ids)+len(sub)))
                    ids+=sub
                ids+=[tokenizer.sep_token_id]
                assert len(ids)<=256, f'Block too long: {len(ids)}'
                encodings.append(ids);maps.append(spans);specs.append((variant,rep))
                audit.append({'bank':bank,'context':context,'poem':poems[rec['poem']]['id'],
                    'start_line':rec['start']+1,'end_line':rec['end'],'variant':variant,'replicate':rep,
                    'subtokens':len(ids),'unknown_subtokens':sum(i==tokenizer.unk_token_id for i in ids),
                    'mask_count':sum(i==tokenizer.mask_token_id for i in ids)})
            maxlen=max(map(len,encodings))
            input_ids=torch.tensor([s+[tokenizer.pad_token_id]*(maxlen-len(s)) for s in encodings],device=device)
            attention=torch.tensor([[1]*len(s)+[0]*(maxlen-len(s)) for s in encodings],device=device)
            with torch.inference_mode():
                hs=model(input_ids=input_ids,attention_mask=attention,output_hidden_states=True).hidden_states
                pooled={k:torch.stack([hs[i] for i in layers]).mean(0).cpu().numpy()
                        for k,layers in design['layer_sets'].items()}
            func=np.array([u['func'] for u in us])
            assert func.sum()>0
            for layer,hidden in pooled.items():
                block_values=collections.defaultdict(list)
                for row,((variant,rep),spans) in enumerate(zip(specs,maps)):
                    wordvec=np.stack([hidden[row,a:b].mean(0) for a,b in spans])
                    if variant=='raw':
                        block_values['raw'].append(wordvec.mean(0))
                        block_values['function'].append(wordvec[func].mean(0))
                    else: block_values[variant].append(wordvec[func].mean(0))
                for v in views: views[v][layer].append(np.mean(block_values[v],axis=0))
            for v in weights: weights[v].append(len(us) if v=='raw' else int(func.sum()))
            if bi%20==0: print(f'Bank {bank}: {bi+1}/{len(records)} blocks; {time.time()-start_time:.1f}s',flush=True)
        for v in views:
            arrays[f'{bank}_{v}_weights']=np.array(weights[v])
            for layer in views[v]: arrays[f'{bank}_{v}_{layer}']=np.array(views[v][layer])
        arrays[f'{bank}_poem']=np.array([r['poem'] for r in records])
        arrays[f'{bank}_start']=np.array([r['start'] for r in records])
        arrays[f'{bank}_end']=np.array([r['end'] for r in records])
    np.savez_compressed(OUT/'block_embeddings.npz',**arrays)
    (OUT/'tokenization_audit.json').write_text(json.dumps(audit,indent=2))
    (OUT/'function_words.json').write_text(json.dumps(sorted(FUNCTION_WORDS),indent=2))
    import importlib.metadata
    env={p:importlib.metadata.version(p) for p in ['torch','transformers','tokenizers','numpy','scipy','scikit-learn','matplotlib','stanza','pypdf']}
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(args.model).iterdir() if p.is_file()}
    (OUT/'run_manifest.json').write_text(json.dumps({'device':device,'elapsed_seconds':time.time()-start_time,
        'versions':env,'model_files_sha256':hashes,'design_sha256':hashlib.sha256((OUT/'design.json').read_bytes()).hexdigest()},indent=2))
    print('Embedding finished',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--model',required=True);ap.add_argument('--stanza',required=True);ap.add_argument('--cpu',action='store_true')
    run(ap.parse_args())
