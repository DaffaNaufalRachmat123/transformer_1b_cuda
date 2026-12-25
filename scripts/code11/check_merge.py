"""Check the physical code11 release, cross-stream dedup, ticket split and paired eval."""
import gzip,hashlib,json
from collections import Counter
from pathlib import Path
from corpus import ROOT,META,BUCKET,eval_repo

def check():
    tokens=Counter();seen=set();total=0
    for marker in META.glob('*.json'):
        m=json.loads(marker.read_text());ct=Counter()
        if 'shards' not in m:continue
        for name,digest in m['shards'].items():
            matches=list(ROOT.glob('code_*/'+name));assert len(matches)==1
            with matches[0].open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest,name
        with gzip.open(META/m['provenance'],'rt') as prov:
            for r in map(json.loads,prov):
                h=bytes.fromhex(r['sha256']);assert h not in seen and r['shard'] in m['shards'];seen.add(h);ext=r['path'].rsplit('.',1)[-1].lower();ct[ext]+=r['tokens'];assert not eval_repo(r['repo'])
        assert dict(ct)==m['tokens'];tokens.update(ct)
    data=Path('rl_train_data');ids=set();mix=Counter();objectives=Counter();anchors=Counter();train_repos=set()
    with (data/'train.jsonl').open() as f:
        for r in map(json.loads,f):
            total+=1
            if r.get('setup') in ('fact-anchor-v1','trans-anchor-v1'):
                spec=json.loads(r['tests']);assert isinstance(spec,dict) and r['expected_output'].strip();anchors[r['setup']]+=1;continue
            if not r.get('setup','').startswith('code11-'):continue
            assert r['task'] not in ids and not eval_repo(r['repo']);ids.add(r['task']);train_repos.add(r['repo'].lower());mix[r['code_lang']]+=1;objectives[r['kind']]+=1
            if r['setup']=='code11-path-v1':assert r['expected_output'].endswith(('.go','.ts','.tsx','.py'))
            elif r['setup']=='code11-tool-v1':
                call=json.loads(r['expected_output'])
                assert isinstance(call,dict) and call.get('tool') in ('search','outline','read','edit','run_test')
            else:assert (data/'harness/tasks'/(r['task']+'.json')).is_file()
    assert total==json.loads((data/'manifest.json').read_text())['rows']['train']
    for l in (data/'SHA256SUMS').read_text().splitlines():
        digest,name=l.split('  ')
        with (data/name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest
    arms={};langs={}
    for r in map(json.loads,(data/'benchmark/paired_eval.jsonl').open()):
        t=r['task'];assert t not in ids and r['repo'].lower() not in train_repos;assert (data/'benchmark/harness/tasks'/(t+'.json')).is_file();arms.setdefault(t,set());assert r['arm'] not in arms[t];arms[t].add(r['arm']);langs[t]=r['code_lang']
    assert all(s=={'file_given','discover'} for s in arms.values());print(json.dumps(dict(pretrain_tokens=tokens,documents=len(seen),rl=mix,objectives=objectives,anchors=anchors,eval=Counter(langs.values())),indent=2))
if __name__=='__main__':check()
