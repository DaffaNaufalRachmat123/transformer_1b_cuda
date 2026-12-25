"""Validate and bundle a completed local release after count_tokens.cpp has run."""
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path
from collect import BPEReference,HERE


def package(root):
    tok=BPEReference(); stats={};families={'train':set(),'eval':set()}
    docs=[line.split('\t') for line in (root/'metadata/token_counts.tsv').read_text().splitlines()]
    assert {Path(row[0]).name for row in docs}=={p.name for p in (root/'corpus/code').glob('*.txt')}
    stats['corpus']=dict(documents=sum(int(row[1]) for row in docs),tokens=sum(int(row[2]) for row in docs),bytes=sum(p.stat().st_size for p in (root/'corpus/code').glob('*.txt')))
    for stage in ['sft','dpo','rl']:
        counts={};seen=set()
        for f in sorted((root/stage).glob('*.jsonl')):
            n=0;length=0
            for line in f.open():
                r=json.loads(line);n+=1
                if stage=='sft': fields=[r['text']]; key=r['text']
                else:
                    prefix=f"<|system|>{r['system']}<|user|>{r['prompt']}<|assistant|>"
                    fields=[prefix+r[k]+'<|end|>' for k in ('chosen','rejected')] if stage=='dpo' else [prefix];key=tuple(r.get(k) for k in ('prompt','chosen','rejected','tests'))
                    if stage=='dpo':assert r['chosen']!=r['rejected']
                    else:
                        cases=json.loads(r['tests']);assert len(cases['inputs'])==len(cases['outputs'])>0 and r['setup']=='typescript-contract-v1'
                assert key not in seen,(stage,f,n);seen.add(key)
                length=max(length,*(len(tok.encode(text,add_bos=True)) for text in fields))
                if r['source']=='original_ts_contracts_v1':families['eval' if 'eval' in f.name else 'train'].add(r['task'])
            assert n>0 and length<=(768-384 if stage=='rl' else 1024),(f,n,length)
            counts[f.name]=dict(rows=n,max_tokens=length)
        stats[stage]=counts
    assert not families['eval']&families['train']
    (root/'metadata/stats.json').write_text(json.dumps(stats,indent=2)+'\n')
    tools=root/'tools';tools.mkdir(exist_ok=True)
    for name in ['overlay.py','verifier.py','runner.cjs','Dockerfile','sources.tsv']:
        shutil.copyfile(HERE/name,tools/name)
    shutil.copyfile(HERE.parents[1]/'running_commands/TYPESCRIPT_V8_RESUME.md',root/'README.md')
    hashes=root/'SHA256SUMS';files=sorted(p for p in root.rglob('*') if p.is_file() and p!=hashes)
    hashes.write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}\n' for p in files))
    zpath=root.with_suffix('.zip');tmp=zpath.with_suffix('.zip.part')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files+[hashes]:z.write(p,p.relative_to(root.parent))
    with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
    tmp.replace(zpath);print(json.dumps(stats,indent=2));print(zpath,zpath.stat().st_size,hashlib.sha256(zpath.read_bytes()).hexdigest())


if __name__=='__main__':package(Path(sys.argv[1]))
