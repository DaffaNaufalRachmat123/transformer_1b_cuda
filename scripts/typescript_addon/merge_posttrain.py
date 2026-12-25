"""Assemble trainer-native folders. Eval wins across source pools and stages."""
import ctypes
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

ROOT=Path.cwd();HERE=Path(__file__).resolve().parent


def h(*s):return hashlib.blake2b(json.dumps(s,ensure_ascii=False,separators=(',',':')).encode(),digest_size=20).digest()


def prompt(r):
    if 'text' in r:
        return r['text'].split('<|user|>',1)[-1].rsplit('<|assistant|>',1)[0]
    return r['prompt']


def qhash(s):return h(' '.join(s.split()))


def inventory(stage):
    originals=Path('rl_data' if stage=='rl' else 'sft_data'); sources=[]
    for d in originals.iterdir():
        if d.is_dir() and (stage=='rl' or d.name.startswith(stage+'_')):sources+=list(d.glob('*.jsonl'))
    for d in ('ts_addon_v1','ts_post_v2','ts_sft_v3'):sources+=list((Path('data')/d/stage).glob('*.jsonl'))
    return sorted(sources,key=lambda p:('sft_mixed_enja' not in str(p),str(p)))


def fields(stage,r):
    if stage=='sft':return [r['text']]
    if stage=='dpo':return [r[k] for k in ('system','prompt','chosen','rejected')]
    return [r.get(k,'') for k in ('system','prompt','setup','tests','mock_input','expected_output')]


def valid(stage,r):
    if stage=='sft':
        t=r['text'];return '<|user|>' in t and '<|assistant|>' in t and t.endswith('<|end|>') and all(a.split('<|end|>')[0].strip() for a in t.split('<|assistant|>')[1:]) and not re.search(r'<\|assistant\|>(?:(?!<\|end\|>).)*?<\|user\|>',t,flags=re.S)
    if not r['prompt'].strip():return False
    if stage=='dpo':return r['chosen'].strip() and r['rejected'].strip() and r['chosen']!=r['rejected']
    return bool(r.get('tests') or r.get('expected_output'))


def texts(stage,r):
    if stage=='sft':return [r['text']]
    prefix=f"<|system|>{r.get('system','')}<|user|>{r['prompt']}<|assistant|>"
    return [prefix+r[k]+'<|end|>' for k in ('chosen','rejected')] if stage=='dpo' else [prefix]


def heldout(f):return bool(set(re.split(r'[^a-z0-9]+',f.stem.lower())) & {'eval','test','holdout'})


def main():
    stages=('sft','dpo','rl');inv={s:inventory(s) for s in stages};blocked=set();task_ids=set();fact_ids=set();translation=set()
    for s,files in inv.items():
        for f in filter(heldout,files):
            for l in f.open():blocked.add(qhash(prompt(json.loads(l))))
    for f in [*Path('eval_data').glob('*.jsonl'),*Path('data/eval').glob('*.jsonl'),Path('data/gsm8k/test.jsonl')]:
        for l in f.open():
            row=json.loads(l)
            if row.get('fact_id'):fact_ids.add(row['fact_id'])
            if 'text' in row and '<|user|>' in row['text']:blocked.add(qhash(prompt(row)))
            if 'en' in row and 'ja' in row:translation.update((qhash(row['en']),qhash(row['ja'])))
            for k in ('question','prompt','source_text'):
                if isinstance(row.get(k),str):blocked.add(qhash(row[k]))
            if f.name in ('mbpp_heldout.jsonl','humaneval.jsonl') and row.get('task'):task_ids.add(row['task'])
    assert all(not Path(s+'_train_data').exists() for s in stages),'Refusing to replace an existing release'
    with tempfile.TemporaryDirectory(dir=ROOT,prefix='.build-posttrain-') as temp:
        work=Path(temp);libpath=work/'length.so';subprocess.run(['c++','-O2','-std=c++17','-shared','-fPIC','-Ibpe',str(HERE/'length_api.cpp'),'bpe/bpe_tokenizer.cpp','-o',libpath],check=True);lib=ctypes.CDLL(str(libpath));lib.bpe_length.argtypes=[ctypes.c_char_p,ctypes.c_size_t];assert lib.init_bpe(b'bpe_v9.bin')
        def length(s):b=s.encode();return lib.bpe_length(b,len(b))
        for s in stages:
            out=work/(s+'_train_data');out.mkdir();seen=set();manifest={};ts=Counter();tot=Counter()
            with (out/'train.jsonl').open('w') as train,(out/'eval.jsonl').open('w') as ev:
                for f in sorted(inv[s],key=lambda f:not heldout(f)):
                    is_eval=heldout(f);stats=Counter();dest=ev if is_eval else train;split='eval' if is_eval else 'train'
                    for l in f.open():
                        stats['input']+=1;r=json.loads(l);key=h(*fields(s,r))
                        tr=r.get('family')=='translation' or 'trans' in r.get('task','')
                        target=r.get('text','').rsplit('<|assistant|>',1)[-1].removesuffix('<|end|>') if s=='sft' else r.get('chosen','')
                        if not is_eval and (qhash(prompt(r)) in blocked or r.get('task','') in task_ids or r.get('fact_id','') in fact_ids or tr and qhash(target) in translation):stats['holdout_prompt_or_task']+=1;continue
                        if key in seen:stats['duplicate']+=1;continue
                        seen.add(key)
                        if not valid(s,r):stats['malformed']+=1;continue
                        if any(length(v)>({'rl':752}.get(s,1024)) for v in texts(s,r)):stats['over_length']+=1;continue
                        dest.write(json.dumps(r,ensure_ascii=False)+'\n');stats['kept']+=1;tot[split]+=1
                        if r.get('code_lang','').lower() in ('typescript','tsx','ts'):ts[split]+=1
                    manifest[str(f)]=dict(stats)
            assert tot['train'] and ts['train'];report=dict(rows=tot,explicit_ts=ts,token_limits={'sft':1024,'dpo':1024,'rl':752}[s],sources=manifest);(out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n');print(s,dict(tot),dict(ts),flush=True)
            notices=out/'licenses';notices.mkdir()
            for d in ('ts_addon_v1','ts_post_v2'):
                for p in (Path('data')/d/'licenses').iterdir():shutil.copyfile(p,notices/p.name)
            shutil.copyfile('data/ts_post_v2/history_sources.json',out/'ts_history_sources.json')
            if s=='sft' and Path('data/ts_sft_v3/sources.json').is_file():
                shutil.copyfile('data/ts_sft_v3/sources.json',out/'ts_v3_sources.json')
                for p in Path('data/ts_sft_v3/licenses').iterdir():shutil.copyfile(p,notices/('v3_'+p.name))
        for s in stages:os.rename(work/(s+'_train_data'),s+'_train_data')


if __name__=='__main__':main()
