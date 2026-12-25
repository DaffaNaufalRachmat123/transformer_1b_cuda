"""Pair upstream reference modules with independent Exercism canonical test vectors.
Only retain tasks where the reference passes every selected vector and a
type-correct, single-operator mutation demonstrably changes behavior.
"""
import concurrent.futures
import json
import re
import subprocess
import sys
from pathlib import Path
import tarfile

from collect import BPEReference,write_row
from verifier import MARKER,run,same

TRACK='73ab2c1b210431092f5a45683a96e2d3fb3012d1'
SPEC='81954f93026566a011560c8ae3a9a58f18c6b0fd'


def leaves(cases):
    for c in cases:
        if 'cases' in c: yield from leaves(c['cases'])
        elif not ('reimplements' in c or isinstance(c['expected'],dict) and 'error' in c['expected']): yield c


def main(out,cache):
    spec=cache/(SPEC+'.tar.gz')
    if not spec.exists():
        subprocess.run(['curl','--retry','3','-fsSL','https://codeload.github.com/exercism/problem-specifications/tar.gz/'+SPEC,'-o',str(spec)],check=True)
    tok=BPEReference(); jobs=[]
    with tarfile.open(cache/(TRACK+'.tar.gz')) as track, tarfile.open(spec) as specs:
        files={m.name.partition('/')[2]:m for m in specs if m.isfile()}
        (out/'licenses/exercism_problem-specifications_LICENSE').write_bytes(specs.extractfile(files['LICENSE']).read())
        for m in track:
            if not m.name.endswith('/.meta/proof.ci.ts') or '/practice/' not in m.name:continue
            slug=m.name.split('/')[-3]; path=f'exercises/{slug}/canonical-data.json'
            if path not in files:continue
            code=track.extractfile(m).read().decode().strip()
            names=re.findall(r'^export (?:function|const) (\w+)',code,re.M)
            if len(names)!=1 or 'import ' in code or len(code)>1400:continue
            data=list(leaves(json.load(specs.extractfile(files[path]))['cases']))
            if not data or len({v['property'] for v in data})!=1:continue
            # Single-argument adapters only; avoid guessing multi-argument order.
            data=[v for v in data if len(v['input'])==1 and list(v['input'].values())[0] is not None]
            if len(data)<3:continue
            inputs=[next(iter(v['input'].values())) for v in data]; outputs=[v['expected'] for v in data]
            rows=list(zip(inputs,outputs)); rows=rows[:64]; inputs,outputs=map(list,zip(*rows))
            # Rename all calls as well (recursive functions). Avoid colliding with locals.
            good=re.sub(r'\b'+names[0]+r'\b','solve',code) if names[0]!='solve' and not re.search(r'\bsolve\b',code) else code
            if not re.search(r'export (function|const) solve\b',good):continue
            if len(tok.encode(good))>350:continue
            jobs.append((slug,good,inputs,outputs))
    def grade(job):
        slug,good,ins,outs=job
        if not same(run(good,ins),outs):return []
        pairs=[]
        ops={'===':'!==','!==':'===','<=':'<','>=':'>',' + ':' - ',' - ':' + ',' && ':' || ',' || ':' && ',' < ':' <= ',' > ':' >= '}
        for match in list(re.finditer('|'.join(map(re.escape,ops)),good))[:10]:
            bad=good[:match.start()]+ops[match[0]]+good[match.end():]
            actual=run(bad,ins)
            if isinstance(actual,list) and len(actual)==len(outs) and not same(actual,outs):
                pairs.append((bad,next(i for i,(a,b) in enumerate(zip(actual,outs)) if not same(a,b))))
                if len(pairs)==2:break
        return pairs
    n=0
    with concurrent.futures.ThreadPoolExecutor(3) as pool, (out/'dpo/exercises_train.jsonl').open('x') as dp,(out/'rl/exercises_train.jsonl').open('x') as rl:
        for (slug,good,ins,outs),pairs in zip(jobs,pool.map(grade,jobs)):
            for bad,index in pairs:
                # One observed failure in the ticket, other canonical cases stay with verifier.
                desc=f'Repair the {slug} TypeScript module. Example: solve({json.dumps(ins[index])}) must return {json.dumps(outs[index])}. Preserve the intended behavior for other inputs.'
                p=desc+'\n```typescript\n'+bad+'\n```'; system='Return only the corrected TypeScript module.'
                prefix=f'<|system|>{system}<|user|>{p}<|assistant|>'
                if len(tok.encode(prefix,add_bos=True))+384>768:continue
                if max(len(tok.encode(prefix+v+'<|end|>',add_bos=True)) for v in (good,bad))>1024:continue
                common=dict(system=system,task=slug,lang='en',code_lang='typescript',source='exercism/typescript@'+TRACK,case_source='exercism/problem-specifications@'+SPEC)
                # No verbatim bad input in the DPO prompt; both candidates get identical context.
                sig=next(line for line in good.splitlines() if line.startswith('export ')).split('{')[0]
                dp_prompt=desc+'\nType signature (or declaration prefix): '+sig
                write_row(dp,prompt=dp_prompt,chosen=good,rejected=bad,**common)
                write_row(rl,prompt=p,setup=MARKER,kind='ts_contract',mock_input='',expected_output='',tests=json.dumps(dict(inputs=ins,outputs=outs),ensure_ascii=False),**common)
                n+=1
    print('Additional pairs / RL tasks verified:',n)


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
