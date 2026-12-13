import os,json,subprocess,sys
from pathlib import Path
p=Path('outputs/latinbert-topic-transfer');w=Path('work/latinbert-topic-transfer')
plan=json.loads((p/'experiment_plan.json').read_text());completed=[]
# Paired runs close together; alternate method order to reduce systematic runtime order effects.
for i,seed in enumerate(plan['seeds']):
 for held in plan['folds']:
  for method in (plan['samplers'] if i%2==0 else plan['samplers'][::-1]):
   name=f'{held.lower()}_{method}_{seed}';mp=p/'runs'/name/'manifest.json'
   if mp.exists() and json.loads(mp.read_text())['status']=='complete':completed.append(name);continue
   env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',VECLIB_MAXIMUM_THREADS='2')
   with (w/f'{name}.log').open('w') as log:
    result=subprocess.run([sys.executable,'-u',str(p/'train.py'),'--held',held,'--method',method,'--seed',str(seed)],stdout=log,stderr=subprocess.STDOUT,env=env)
   if result.returncode:raise SystemExit(f'Failed {name}; see {log.name}')
   completed.append(name);print('FINISHED',len(completed),'/',plan['runs'],name,flush=True)
   (p/'completed_runs.json').write_text(json.dumps(completed,indent=2))
lock={'status':'all_training_complete','checkpoint_rule':plan['checkpoint_policy'],'runs':{name:json.loads((p/'runs'/name/'manifest.json').read_text())['adapter_sha256'] for name in completed},'test_metrics_examined_during_this_experiment':False}
lock_path=p/'selection_locked.json'
if lock_path.exists():
 assert json.loads(lock_path.read_text())==lock, 'Refusing to replace an existing selection lock'
else:lock_path.write_text(json.dumps(lock,indent=2))
print('ALL TRAINING COMPLETE',flush=True)
