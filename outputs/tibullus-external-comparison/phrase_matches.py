"""Exact six-word matches in the sampled reference corpus, not authorship assignments."""
from pathlib import Path
from collections import defaultdict
import json

OUT=Path(__file__).resolve().parent
docs=json.loads((OUT/'corpus.json').read_text())
index=defaultdict(list)
for d in docs:
    if d['split']=='target':continue
    for segment in d['segments']:
        ts=segment['tokens']
        for i in range(len(ts)-5):
            index[tuple(t['norm'] for t in ts[i:i+6])].append({'reference':d['id'],
                'line':ts[i]['source_line'],'source_url':d['source_url']})
matches=[]
for d in docs:
    if d['split']!='target':continue
    for segment in d['segments']:
        ts=segment['tokens']
        for i in range(len(ts)-5):
            key=tuple(t['norm'] for t in ts[i:i+6])
            if key in index:matches.append({'poem':d['reference'],'line':ts[i]['source_line'],
                'phrase':' '.join(key),'references':index[key]})
(OUT/'exact_phrase_matches.json').write_text(json.dumps(matches,indent=2))
print(json.dumps(matches,indent=2))
