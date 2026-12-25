"""Add unique RL tickets with a deterministic changed-implementation-path reward."""
import json,re
from collections import Counter
from tickets import CACHE,OUT,PRREV,SOURCE,sections,safe,eval_repo,native,SKIP,pq

def main():
    n=native();used=set();counts=Counter();seen=set();repos=Counter();quota={'go':1700,'ts':2000}
    for folder in ('rl','eval'):
        for f in (OUT/folder).glob('*.jsonl'):
            for r in map(json.loads,f.open()):
                used.add(r['task']);seen.add(r['prompt'])
                if folder=='rl':counts['ts' if r['code_lang'] in ('typescript','tsx') else r['code_lang']]+=1
    target=OUT/'rl/localize_train.jsonl';tmp=target.with_suffix('.pending');assert not target.exists();added=Counter();sys='Identify the implementation file most likely to need the fix. Return one repository-relative path and no prose.'
    with tmp.open('w') as out:
        for f in sorted(CACHE.glob('prs-*.parquet')):
            if all(counts[k]>=v for k,v in quota.items()):break
            for batch in pq.ParquetFile(f).iter_batches(batch_size=64,columns=['repo','instance_id','base_commit','license','patch','test_patch','problem_statement','FAIL_TO_PASS','PASS_TO_PASS']):
                for r in batch.to_pylist():
                    repo=r['repo'];iid=r['instance_id'];
                    if iid in used or repo and (eval_repo(repo) or repos[repo]>=45):continue
                    files=sections(r['patch'] or '');paths=[p for p,_ in files if p.endswith(('.go','.ts','.tsx'))];
                    if len(files)!=1 or len(paths)!=1:continue
                    path=paths[0];g='go' if path.endswith('.go') else 'ts';lang='go' if g=='go' else 'tsx' if path.endswith('.tsx') else 'typescript'
                    if counts[g]>=quota[g] or SKIP.search(path) or re.search(r'(?i)(__tests__|tests?/|\.test\.|\.spec\.|_test\.go$|\.d\.ts$)',path) or not safe(r):continue
                    issue=r['problem_statement'].strip();q=f"Repo: {repo}\nIssue: {issue[:820]}\nFailing check: {r['FAIL_TO_PASS'][0]}"
                    if q in seen or path.lower() in q.lower() or n(f'<|system|>{sys}<|user|>{q}<|assistant|>'.encode())>383:continue
                    row=dict(system=sys,prompt=q,expected_output=path,mock_input='',setup='code11-path-v1',tests='',kind='repo_path',objective='localize_from_failure',task=iid,lang='en',code_lang=lang,source=SOURCE,revision=PRREV,repo=repo,commit=r['base_commit'],license=r['license']);out.write(json.dumps(row,ensure_ascii=False)+'\n');seen.add(q);used.add(iid);counts[g]+=1;added[lang]+=1;repos[repo]+=1
                if all(counts[k]>=v for k,v in quota.items()):break
    tmp.replace(target);print('Added path-reward tickets:',dict(added),'new distribution:',dict(counts))
if __name__=='__main__':main()
