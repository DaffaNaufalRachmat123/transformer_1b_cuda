"""Select distinct TS/TSX repair tickets with retrievable pinned task images for paired eval."""
import concurrent.futures, functools, json, re
from collections import Counter
from pathlib import Path
from urllib.request import urlopen
from urllib.error import HTTPError
from tickets import CACHE,OUT,SOURCE,PRREV,safe,sections,eval_repo,SKIP,pq
import harbor_tasks.task_files as hf

def pinned(r):
    repo=r['repo'].lower().replace('/','-');tag=r['instance_id'].rsplit('-',1)[1]+'-'+r['base_commit'][:7]
    try:
        with urlopen(f'https://hub.docker.com/v2/repositories/swerebenchv2/{repo}/tags/{tag}',timeout=10) as resp: digest=json.load(resp)['digest']
        if re.fullmatch(r'sha256:[0-9a-f]{64}',digest):return f'docker.io/swerebenchv2/{repo}:{tag}@{digest}'
    except (HTTPError,OSError,KeyError):pass

def main():
    old=OUT/'offline_eval.jsonl';rows=[json.loads(l) for l in old.open()];used={r['task'] for r in rows};remaining=100-sum(r['code_lang'] in ('typescript','tsx') for r in rows)
    if remaining<=0:return
    train=set();specs=OUT/'harness';hf.grader_source=functools.lru_cache(None)(hf.grader_source);cols=['instance_id','license','repo','pull_number','base_commit','problem_statement','patch','test_patch','FAIL_TO_PASS','PASS_TO_PASS','install_config'];groups={};chosen=[]
    for stage in ('sft','dpo','rl'):
        for r in map(json.loads,Path(stage+'_train_data/train.jsonl').open()):train.add((r.get('repo') or r.get('source') or '').split('@')[0].lower())
    original=CACHE/'rebench2.parquet';files=[original] if original.exists() else sorted(CACHE.glob('prs-*.parquet'))
    if original in files:cols.remove('pull_number')
    for f in files:
        with f.open('rb') as stream:
            stream.seek(-4,2)
            if stream.read()!=b'PAR1':continue
        for b in pq.ParquetFile(f).iter_batches(batch_size=96,columns=cols):
            for r in b.to_pylist():
                repo=r['repo'];iid=r['instance_id'];
                if not eval_repo(repo) or repo.lower() in train or iid in used or not re.fullmatch(r'[\w.-]+__[\w.-]+-\d+',iid):continue
                paths=[p for p,_ in sections(r['patch'] or '')];code=[p for p in paths if p.endswith(('.ts','.tsx')) and not SKIP.search(p) and not re.search(r'(?i)(?:__tests__|tests?/|\.spec\.|\.test\.)',p)]
                if not code or len(paths)>5 or not safe(r) or not r['install_config'] or not r['install_config'].get('test_cmd'):continue
                r['files']=paths;r['code_lang']='tsx' if any(p.endswith('.tsx') for p in code) else 'typescript';groups.setdefault(repo,[]).append(r)
    # Round robin to avoid spending all evaluation slots on one framework.
    candidates=[group[i] for i in range(max(map(len,groups.values()),default=0)) for group in groups.values() if i<len(group)];families={(r['repo'],r['commit']) for r in rows}
    with concurrent.futures.ThreadPoolExecutor(12) as pool:
        for start in range(0,len(candidates),48):
            chunk=candidates[start:start+48]
            for r,image in zip(chunk,pool.map(pinned,chunk)):
                family=(r['repo'],r['base_commit']);iid=r['instance_id']
                if not image or family in families or iid in used:continue
                r.update(workdir='/'+r['repo'].split('/')[1],test_files=[p for p,_ in sections(r['test_patch'])],test_env=[]);parser=r['install_config']['log_parser'];fs=hf.verifier_files(r);gp=specs/'graders'/(parser+'.py');gp.write_text(fs['tests/grade.py']);(specs/'tasks'/(iid+'.json')).write_text(json.dumps(dict(image=image,workdir=r['workdir'],env=[],files=r['files'],parser=parser,script=fs['tests/test.sh'],test_patch=r['test_patch'],config=json.loads(fs['tests/config.json']))));used.add(iid);families.add(family)
                chosen.append(dict(task=iid,repo=r['repo'],commit=r['base_commit'],code_lang=r['code_lang'],source='nebius/SWE-rebench-V2' if original in files else SOURCE,revision='d7608f017a29ab256400ad4b73d5248d97204966' if original in files else PRREV,license=r['license'],prompt=r['problem_statement'],system='Repair this checkout. Return a git diff.',kind='repo_patch'));print('held-out',len(chosen),iid,flush=True)
                if len(chosen)==remaining:break
            if len(chosen)==remaining:break
    tmp=old.with_suffix('.partial');tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows+chosen));tmp.replace(old);print('Added:',Counter(r['code_lang'] for r in chosen))
if __name__=='__main__':main()
