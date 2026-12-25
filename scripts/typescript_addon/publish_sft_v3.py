"""Publish checked additions to an existing local release; leave its eval split intact."""
import hashlib,json,shutil,tempfile,os
from pathlib import Path
from collections import Counter
from merge_posttrain import h,qhash,prompt,valid


def main():
    base=Path('sft_train_data');addon=Path('data/ts_sft_v3');src=addon/'sft/train.jsonl';manifest=json.loads((base/'manifest.json').read_text());assert str(src) not in manifest['sources']
    def digest(p):
        with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
    for line in (base/'SHA256SUMS').read_text().splitlines():
        sha,name=line.split('  ');assert digest(base/name)==sha,name
    blocked=set();seen=set(); langs=Counter();tasks=Counter();repos=Counter()
    for stage in ('sft','dpo','rl'):
        for row in map(json.loads,Path(stage+'_train_data/eval.jsonl').open()):blocked.add(qhash(prompt(row)))
    oldrows=0
    for row in map(json.loads,(base/'train.jsonl').open()):
        oldrows+=1
        if row.get('code_lang') in ('typescript','tsx','ts'):langs[row['code_lang']]+=1
        seen.add(h(row['text']))
    assert oldrows==manifest['rows']['train'] and sum(langs.values())==manifest['explicit_ts']['train'];oldlangs=langs.copy()
    for r in map(json.loads,src.open()):
        k=h(r['text']);assert valid('sft',r) and k not in seen and qhash(prompt(r)) not in blocked and r['code_lang'] in ('typescript','tsx');seen.add(k);langs[r['code_lang']]+=1;tasks[r['task']]+=1;repos[r['source']]+=1
    n=sum(tasks.values());assert n>0 and n==sum(sum(v['counts'].values()) for v in json.loads((addon/'sources.json').read_text()).values());manifest['sources'][str(src)]={'input':n,'kept':n};manifest['rows']['train']+=n;manifest['explicit_ts']['train']+=n
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        tmp=Path(tmp);p=tmp/'train.jsonl';shutil.copyfile(base/'train.jsonl',p)
        with p.open('ab') as dest, src.open('rb') as f:shutil.copyfileobj(f,dest)
        assert sum(1 for _ in p.open('rb'))==manifest['rows']['train'];(tmp/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');(tmp/'SHA256SUMS').write_text(f'{digest(p)}  train.jsonl\n{digest(base/"eval.jsonl")}  eval.jsonl\n');shutil.copyfile(addon/'sources.json',tmp/'ts_v3_sources.json')
        for f in (addon/'licenses').iterdir():shutil.copyfile(f,base/'licenses'/('v3_'+f.name))
        report={'previous_rows':oldrows,'previous_ts':oldlangs,'new_rows':manifest['rows']['train'],'new_ts':langs,'addition_tasks':tasks,'addition_repos':repos};(tmp/'ts_expansion.json').write_text(json.dumps(report,indent=2)+'\n')
        for f in list(tmp.iterdir()):os.replace(f,base/f.name)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
