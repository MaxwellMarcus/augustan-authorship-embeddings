from pathlib import Path
import argparse,hashlib,json,time
import numpy as np
import torch
from transformers import AutoModel,PreTrainedTokenizerFast
from style import units,NAME_FORMS

OUT=Path(__file__).resolve().parent

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',required=True);ap.add_argument('--stanza',required=True);args=ap.parse_args()
    torch.set_num_threads(4);torch.manual_seed(20261117)
    source=json.loads((OUT/'corpus.json').read_text());annotated=OUT/'annotated_corpus.json'
    if annotated.exists():docs=json.loads(annotated.read_text())
    else:
        import stanza
        nlp=stanza.Pipeline('la',dir=args.stanza,processors='tokenize,pos',package='perseus',tokenize_pretokenized=True,
                           use_gpu=False,download_method=None,verbose=False)
        docs=source;t0=time.time()
        for di,d in enumerate(docs):
            for seg in d['segments']:
                groups=[[t for t in seg['tokens'] if a<=t['line']<a+4] for a in range(0,len(seg['lines']),4)]
                tagged=nlp([[t['norm'] for t in group] for group in groups])
                for group,sent in zip(groups,tagged.sentences):
                    assert len(group)==len(sent.words)
                    for t,w in zip(group,sent.words):
                        assert t['norm']==w.text;t['upos']=w.upos;t['feats']=w.feats or ''
            if di%20==0:print('Tagged',di+1,'/',len(docs),round(time.time()-t0,1),'s',flush=True)
        annotated.write_text(json.dumps(docs,indent=2))
    assert [d['id'] for d in docs]==[d['id'] for d in source]
    tok=PreTrainedTokenizerFast.from_pretrained(args.model);model=AutoModel.from_pretrained(args.model).eval()
    device='mps' if torch.backends.mps.is_available() else 'cpu';model.to(device)
    records=[]
    for di,d in enumerate(docs):
        for si,seg in enumerate(d['segments']):
            for start in range(0,len(seg['lines']),4):
                end=min(start+4,len(seg['lines']))
                tt=[t for t in seg['tokens'] if start<=t['line']<end]
                if not tt:continue
                records.append({'doc':di,'segment':si,'start':start,'end':end,'tokens':tt,
                                'source_lines':seg['source_line_numbers'][start:end]})
    emb={v:[] for v in ['raw','function','mask50','mask100']};weights={v:[] for v in emb};cache={};aud=[];t0=time.time()
    for bi,b in enumerate(records):
        us=[{'word':w,'func':f,'proper':t['upos']=='PROPN' or t['norm'] in NAME_FORMS}
            for t in b['tokens'] for w,f in units(t)]
        func=np.array([u['func'] for u in us]);enc=[];allspans=[]
        # Rare function-free passage: retain raw representation; style views have zero vector and zero weight.
        for variant,rep in [('raw',0),('mask50',0),('mask50',1),('mask50',2),('mask100',0)]:
            ids=[tok.cls_token_id];spans=[]
            key=docs[b['doc']]['id']+':'+str(b['segment'])+':'+str(b['start'])+':'+str(rep)
            rng=np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:8],16))
            for u in us:
                w=u['word']
                if w not in cache:cache[w]=tok.encode(w,add_special_tokens=False)
                masked=not u['func'] and (variant=='mask100' or (variant=='mask50' and (u['proper'] or rng.random()<.5)))
                sub=[tok.mask_token_id] if masked else cache[w]
                spans.append((len(ids),len(ids)+len(sub)));ids+=sub
            ids+=[tok.sep_token_id];assert len(ids)<=256
            enc.append(ids);allspans.append(spans)
            aud.append({'block':bi,'variant':variant,'replicate':rep,'length':len(ids),'unk':ids.count(tok.unk_token_id)})
        longest=max(map(len,enc))
        batch=torch.tensor([s+[tok.pad_token_id]*(longest-len(s)) for s in enc],device=device)
        attention=torch.tensor([[1]*len(s)+[0]*(longest-len(s)) for s in enc],device=device)
        with torch.inference_mode():
            hs=model(input_ids=batch,attention_mask=attention,output_hidden_states=True).hidden_states
            h=torch.stack(hs[9:13]).mean(0).cpu().numpy()
        pooled=[]
        for row,spans in enumerate(allspans):
            wordvec=np.stack([h[row,a:z].mean(0) for a,z in spans]);pooled.append(wordvec)
        emb['raw'].append(pooled[0].mean(0));weights['raw'].append(len(us))
        for view,rows in [('function',[0]),('mask50',[1,2,3]),('mask100',[4])]:
            emb[view].append(np.mean([pooled[k][func].mean(0) for k in rows],axis=0) if func.any() else np.zeros(768))
            weights[view].append(int(func.sum()))
        if bi%250==0:print('Embedded',bi+1,'/',len(records),round(time.time()-t0,1),'s',flush=True)
    np.savez_compressed(OUT/'block_embeddings.npz',**{v:np.array(a) for v,a in emb.items()},**{v+'_weights':np.array(a) for v,a in weights.items()})
    (OUT/'blocks.json').write_text(json.dumps(records,indent=2))
    (OUT/'encoding_audit.json').write_text(json.dumps({'blocks':len(records),'inputs':len(aud),'unknown_subtokens':sum(x['unk'] for x in aud),
        'max_subtokens':max(x['length'] for x in aud),'function_free_blocks':sum(w==0 for w in weights['function']),
        'model_revision':'9059203ef18c6f284ef4524e15e325cfab567472','device':device,'elapsed_seconds':time.time()-t0},indent=2))
    print('DONE',len(records),flush=True)

if __name__=='__main__':main()
