"""Merge new shards with existing splits, check hashes and make evaluation win over training."""
from pathlib import Path
import fcntl,hashlib,json,shutil,sys,tempfile,os
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'typescript_addon'))
from merge_posttrain import fields,h,prompt,qhash,valid
from corpus import eval_repo

SRC=Path('data/code11_post');STAGES=('sft','dpo','rl')
def sha(f):
    with f.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def main():
    lock=(SRC/'.publish.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    blocked=set();hold=set();report={}
    for stage in STAGES:
        for r in map(json.loads,Path(stage+'_train_data/eval.jsonl').open()):blocked.add(qhash(prompt(r)))
    for file in (SRC/'eval').glob('*.jsonl'):
        for r in map(json.loads,file.open()):hold.add(r['task']);blocked.add(qhash(prompt(r)))
    for stage in STAGES:
        root=Path(stage+'_train_data');manifest=json.loads((root/'manifest.json').read_text());dsts=sorted((SRC/stage).glob('*train.jsonl'));additional=[]
        if stage=='rl':dsts.extend(sorted((SRC/'eval').glob('*.jsonl')));shutil.copytree(SRC/'harness',root/'harness',dirs_exist_ok=True)
        for line in (root/'SHA256SUMS').read_text().splitlines():
            digest,name=line.split('  ');assert sha(root/name)==digest,name
        for f in dsts:
            previous=manifest['sources'].get(str(f),{}).get('input',0)
            with f.open('rb') as src:lines=sum(1 for _ in src)
            if previous>lines:raise ValueError(f'Previously published source was shortened: {f}')
            if previous<lines:additional.append(f)
        if not additional:continue
        seen=set();langs=Counter();kept=Counter()
        for split in ('train','eval'):
            for r in map(json.loads,(root/(split+'.jsonl')).open()):seen.add(h(*fields(stage,r)))
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            t=Path(tmp);files={}
            try:
                for f in additional:
                    ev=f.parent.name=='eval';split='eval' if ev else 'train';stats=Counter(manifest['sources'].get(str(f),{}));previous=stats['input']
                    if split not in files:shutil.copyfile(root/(split+'.jsonl'),t/(split+'.jsonl'));files[split]=(t/(split+'.jsonl')).open('a')
                    for ix,line in enumerate(f.open()):
                        if ix<previous:continue
                        r=json.loads(line)
                        stats['input']+=1;k=h(*fields(stage,r));assert ev==eval_repo(r['repo']);assert valid(stage,r)
                        if not ev and (r['task'] in hold or qhash(prompt(r)) in blocked):stats['holdout']+=1;continue
                        if k in seen:stats['duplicate']+=1;continue
                        seen.add(k);files[split].write(json.dumps(r,ensure_ascii=False)+'\n');stats['kept']+=1;kept[split]+=1
                        if r['code_lang'] in ('typescript','tsx'):manifest['explicit_ts'][split]+=1
                        langs[f'{split}:{r["code_lang"]}']+=1
                    manifest['sources'][str(f)]=dict(stats)
            finally:
                for s in files.values():s.close()
            for split in files:
                manifest['rows'][split]+=kept[split];assert sum(1 for _ in (t/(split+'.jsonl')).open('rb'))==manifest['rows'][split]
            (t/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');(t/'SHA256SUMS').write_text(''.join(sha((t if split in files else root)/(split+'.jsonl'))+'  '+split+'.jsonl\n' for split in ('train','eval')));shutil.copyfile(SRC/'ATTRIBUTION.txt',root/'licenses/code11_attribution.txt');
            for f in list(t.iterdir()):os.replace(f,root/f.name)
        report[stage]={'added':langs,'rows':manifest['rows']}
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
