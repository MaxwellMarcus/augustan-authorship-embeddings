"""Exercise the public CLI with identical full-cache batching, then compare exported probabilities."""
import json,sys,subprocess
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;ROOT=P.parents[1];W=ROOT/'work/latinbert-author-classifier'
name='propertius_20261120'
base=np.load(W/'test_features.npz');ids=base['ids'].tolist()
corpus={r['id']:r for r in map(json.loads,(ROOT/'outputs/augustan-poetry-corpus/training_pool.jsonl').read_text().splitlines())}
source=W/'inference_input.jsonl';target=W/'inference_output.json'
source.write_text(''.join(json.dumps({'id':x,'model_text':corpus[x]['model_text']})+'\n' for x in ids))
subprocess.run([sys.executable,str(P/'infer.py'),'--input',str(source),'--output',str(target),'--run',str(P/'runs'/name)],check=True)
result=json.loads(target.read_text());lookup={r['id']:r for r in result['predictions']};saved=np.load(P/'runs'/name/'test_predictions.npz')
errors=[]
for split in ['known','unknown']:
 p=np.array([[lookup[i]['probabilities'][a] for a in result['classes']] for i in saved[split+'_ids']])
 errors.append(float(np.max(abs(p-saved[split+'_probabilities']))))
assert max(errors)<1e-6
(P/'inference_check.json').write_text(json.dumps({'fixed_run':name,'fresh_base_encoding':True,'passages':len(ids),
 'public_cli_max_abs_probability_error':max(errors),'batching':'Original global cache order, batch size 24; different padding may yield small float16 rounding differences'},indent=2)+'\n')
print('Inference verified',max(errors))
