"""Project recorded successful OpenHands observations/actions into the 1024 token SFT window."""
import hashlib,json,re
import pyarrow.parquet as pq
from tickets import BLOCK,BAD,CACHE,OUT,native,eval_repo

def main():
    n=native();seen=set();count=0;traces=set();out=OUT/'sft/trajectory_train.jsonl'
    with out.open('x') as f:
        for batch in pq.ParquetFile(CACHE/'gym.parquet').iter_batches(batch_size=4):
            for row in batch.to_pylist():
                msgs=row['messages'];user=msgs[1]['content'];m=re.search(r'/workspace/([^/<\s]+)__([^/<\s]+)__[^/<\s]+',user);problem=re.search(r'<pr_description>(.*?)</pr_description>',user,re.S)
                if not m or not problem:continue
                repo=m[1]+'/'+m[2];issue=problem[1].strip();tid=hashlib.sha256(user.encode()).hexdigest()
                if eval_repo(repo) or BLOCK.search(repo+issue) or BAD.search(issue):continue
                for i in range(3,len(msgs)-1):
                    if msgs[i]['role']!='assistant' or msgs[i-1]['role']!='user' or msgs[i+1]['role']!='user':continue
                    obs=msgs[i-1]['content'];action=msgs[i]['content'];last=msgs[i-2]['content'];m1=re.search(r'<function=(?:str_replace_editor|execute_bash)>.*?</function>',action,re.S)
                    if not m1 or 'EXECUTION RESULT' not in obs:continue
                    ans=m1[0];safe=re.search(r'<parameter=command>(.*?)</parameter>',ans,re.S)
                    if not safe or not re.match(r'^(view|str_replace|insert|pytest\b|python -m pytest\b|grep\b|rg\b|find\b|ls\b|cat\b|sed -n\b)',safe[1].strip()) or BLOCK.search(obs+ans) or BAD.search(obs+ans):continue
                    prev=last[last.rfind('<function='):][:650];q=f'Repo: {repo}\nIssue: {issue[:650]}\nPrevious tool action: {prev}\nObserved output (excerpt):\n{obs[:650]}\nChoose the next tool action.';text=f'<|system|>Continue this recorded repository repair. Return one tool call.<|user|>{q}<|assistant|>{ans}<|end|>'
                    if len(text)>6000 or n(text.encode())>1024 or text in seen:continue
                    seen.add(text);traces.add(tid);count+=1;f.write(json.dumps(dict(text=text,lang='en',family='coding',code_lang='python',task=tid,repo=repo,objective='observed_trajectory_step',source='SWE-Gym/OpenHands-SFT-Trajectories',revision='4aaa5a4a4b5861f4799d2336908760c190ac3b17',license='MIT',step=i),ensure_ascii=False)+'\n')
    print(count,'steps from',len(traces),'distinct successful episodes')
if __name__=='__main__':main()
