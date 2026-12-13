"""Exercise the public inference CLI against exported test vectors after checkpoint lock."""
import json,sys,subprocess
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;ROOT=P.parents[1];WORK=ROOT/'work/latinbert-frozen-head'
name='propertius_20261120'  # Fixed first run, not selected by its test score.
data=np.load(P/'runs'/name/'test_embeddings.npz')
base=np.load(ROOT/'outputs/latinbert-topic-transfer/base_test_embeddings.npz');ids=base['ids'].tolist()
corpus={r['id']:r for r in map(json.loads,(ROOT/'outputs/augustan-poetry-corpus/training_pool.jsonl').read_text().splitlines())}
source=WORK/'inference_input.jsonl';target=WORK/'inference_output.npz'
source.write_text(''.join(json.dumps({'id':x,'model_text':corpus[x]['model_text']})+'\n' for x in ids))
subprocess.run([sys.executable,str(P/'infer.py'),'--input',str(source),'--output',str(target),'--head',str(P/'runs'/name/'head.safetensors')],check=True)
z=np.load(target);assert z['ids'].tolist()==ids
lookup={x:i for i,x in enumerate(ids)}
error=float(np.max(abs(z['vectors'][[lookup[x] for x in data['ids']]]-data['vectors'])))
assert error<1e-5,error
result={'run':name,'passages':len(ids),'public_cli_max_abs_error':error,'tolerance':1e-5,'fresh_base_model_encoding':True,'batching':'Same global ID order and batch size 24 as original base cache','note':'An initial 24-passage subset with different float16 padding/batch composition differed by 0.000192; this check controls batch composition.'}
(P/'inference_check.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
