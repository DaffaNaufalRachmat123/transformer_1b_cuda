"""Ground repair-plan labels in a ticket's failing tests and changed implementation.
Plans are supervised labels, not observations that commands were run locally.
"""
import json,re
from collections import Counter
import pyarrow.parquet as pq
from tickets import CACHE,OUT,REV,V21,SKIP,sections,safe,eval_repo,native

def main():
    n=native();cnt=Counter();seen=set();sys='Give a concise investigation and verification plan for the failing behavior.'
    with (OUT/'sft/plans_train.jsonl').open('x') as sft,(OUT/'dpo/plans_train.jsonl').open('x') as dpo:
        for f in sorted(CACHE.glob('v21-*.parquet')):
            for batch in pq.ParquetFile(f).iter_batches(batch_size=64,columns=['instance_id','repo','license','base_commit','problem_statement','patch','test_patch','FAIL_TO_PASS','PASS_TO_PASS','quality_flags']):
                for r in batch.to_pylist():
                    iid=r['instance_id'];repo=r['repo']
                    if iid in seen or eval_repo(repo) or r['quality_flags'] or not safe(r):continue
                    files=[(p,body) for p,body in sections(r['patch']) if p.endswith(('.tsx','.ts','.go')) and not SKIP.search(p) and not re.search(r'(?i)(?:^|/)(__tests__|tests?|specs?)/|(?:_test\.go|\.(?:test|spec)\.tsx?)$',p)]
                    if not 1<=len(files)<=3:continue
                    path,body=files[0];lang='go' if path.endswith('.go') else 'tsx' if path.endswith('.tsx') else 'typescript';test=r['FAIL_TO_PASS'][0];reg=r['PASS_TO_PASS'][0];
                    if not test or not reg or test==reg or max(len(test),len(reg))>210:continue
                    heads=re.findall(r'^@@ [^\n]*? @@\s*([^\n]+)',body,re.M);sym=next((h.strip()[:96] for h in heads if len(h.strip())>5),'');issue=r['problem_statement'].strip()[:850];q=f'{repo}: {issue}\nReported failing test: {test}';anchor=f' near `{sym}`' if sym else '';a=f'Reproduce `{test}` on the unchanged checkout. Inspect `{path}`{anchor} and trace the behavior reported in the ticket. Make the smallest source change that addresses it. Rerun `{test}` and the regression test `{reg}`.'
                    alt=f'Reproduce `{test}` on the unchanged checkout. Inspect `{path}`{anchor} and update the failing assertion to accept the current result. Leave the implementation unchanged. Rerun only the regression test `{reg}`.';prefix=f'<|system|>{sys}<|user|>{q}<|assistant|>';text=prefix+a+'<|end|>'
                    if max(n(text.encode()),n((prefix+alt+'<|end|>').encode()))>1024:continue
                    meta=dict(task=iid,repo=repo,lang='en',code_lang=lang,source=V21,revision=REV,commit=r['base_commit'],license=r['license'],objective='evidence_grounded_plan');seen.add(iid);sft.write(json.dumps(dict(meta,text=text,family='coding'),ensure_ascii=False)+'\n');dpo.write(json.dumps(dict(meta,system=sys,prompt=q,chosen=a,rejected=alt),ensure_ascii=False)+'\n');cnt[lang]+=1
    print('Grounded plans and plan preferences:',dict(cnt))
if __name__=='__main__':main()
