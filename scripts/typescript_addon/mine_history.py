"""Collect small TS/TSX edits and supervised file-localization tasks from public git history."""
import hashlib
import json
import random
import re
import subprocess
from pathlib import Path
from collect import BPEReference,write_row

OUT=Path('data/ts_post_v2')
REPOS='floating-ui/floating-ui unjs/ufo honojs/hono sindresorhus/type-fest pmndrs/zustand react-hook-form/resolvers sindresorhus/ky toss/es-toolkit remix-run/history'.split()
SKIP=re.compile(r'(?i)security|cve-|exploit|injection|traversal|credential|xss|csrf|spoof|bypass|smuggl|denial.of.service|prototype.pollution|vulnerab|\bauth\b|advisory|secret|password|malware|\battack|redos|sanitize|malicious|\bssrf|cookie|jwt|sandbox|cors|cryptograph|poison')
EXCLUDE=re.compile(r'(?i)(?:^|/)(?:node_modules|dist|build|vendor|generated|fixtures?|snapshots?|website|docs?|examples?|benchmarks?)(?:/|$)|\.d\.ts$|(?:\.test|\.spec|\.stories)\.tsx?$|/tests?/|^test')


def git(p,*args):
    return subprocess.check_output(['git','--git-dir='+str(p),*args]).decode('utf8','replace')


def eligible(path):
    return path.endswith(('.ts','.tsx')) and not EXCLUDE.search(path) and not SKIP.search(path)


def main():
    for name in ['sft','dpo','rl','licenses']:(OUT/name).mkdir(exist_ok=True,parents=True)
    tok=BPEReference(); manifest={};seen=set(); streams={}
    for repo in REPOS:
        p=Path('data/ts_post_cache')/(repo.replace('/','_')+'.git')
        tip=git(p,'rev-parse','HEAD').strip();root=git(p,'ls-tree','--name-only',tip).splitlines()
        licenses=[n for n in root if n.lower().startswith(('license','copying'))]
        assert any('permission is hereby granted' in git(p,'show',tip+':'+n).lower() for n in licenses),repo
        for n in licenses:(OUT/'licenses'/(p.stem+'_'+n)).write_text(git(p,'show',tip+':'+n))
        split='eval' if repo=='remix-run/history' else 'train'
        def put(stage,**row):
            k=stage,split
            if k not in streams:streams[k]=(OUT/stage/('history_'+split+'.jsonl')).open('x')
            write_row(streams[k],**row)
        log=git(p,'log','--min-parents=1','--no-merges','--no-renames','--no-ext-diff','--no-color','--format=%x1e%H%x1f%s','-U4','-p','-n','450',tip,'--','*.ts','*.tsx')
        manifest[repo]={'commit':tip,'split':split,'edit':0,'locate':0};counts=manifest[repo]
        for chunk in log.split('\x1e')[1:]:
            head,_,body=chunk.partition('\n');sha,subject=head.split('\x1f',1)
            if len(subject)<12 or SKIP.search(subject) or re.search(r'(?i)^(?:release|docs|chore|test|ci|style|build|refactor\(deps)|\b(?:prettier|linting|upgrade deps)\b',subject):continue
            patches=re.split(r'^diff --git a/.*? b/',body,flags=re.M)[1:]; raw=[]
            for patch in patches:
                path=patch.split('\n',1)[0];
                if not eligible(path) or 'deleted file mode' in patch[:130]:continue
                raw.append((path,patch))
            if not 1<=len(raw)<=5:continue
            for path,patch in raw:
                # No giant file additions, no syntax-only or disconnected partial diffs.
                if 'new file mode' in patch[:100]:continue
                for hunk in re.split(r'^@@ [^\n]* @@[^\n]*\n',patch,flags=re.M)[1:][:3]:
                    lines=[l for l in hunk.splitlines() if l and l[0] in ' +-'];before='\n'.join(l[1:] for l in lines if l[0]!='+');after='\n'.join(l[1:] for l in lines if l[0]!='-')
                    if not (30<len(before)<1800 and 30<len(after)<1800) or SKIP.search(before+after) or '<|' in before+after or before.split()==after.split() or not re.search(r'(?m)^[+-]\s*(?![*/\s])\S',hunk):continue
                    key=hashlib.sha256((before+'\0'+after).encode()).hexdigest()
                    if key in seen:continue
                    system='Return the revised TypeScript excerpt only. Preserve unrelated context.';prompt=f'Task: {subject}\nFile: {path}\nBefore:\n{before}'
                    chat=f'<|system|>{system}<|user|>{prompt}<|assistant|>{after}<|end|>'
                    if len(tok.encode(chat,add_bos=True))>1024:continue
                    seen.add(key);put('sft',text=chat,lang='en',family='coding',code_lang='tsx' if path.endswith('.tsx') else 'typescript',source=repo,commit=sha,path=path,task='historical_edit');counts['edit']+=1
            if len(raw)!=1 or len(raw[0][1])>14000:continue
            path=raw[0][0];parent=sha+'^'
            # Select decoys from the same pre-change checkout, prefer nearby modules.
            r=subprocess.run(['git','--git-dir='+str(p),'ls-tree','-r','--name-only',parent],capture_output=True,text=True)
            if r.returncode:continue
            tree=[s for s in r.stdout.splitlines() if eligible(s)];
            if path not in tree:continue
            pool=[s for s in tree if Path(s).parent==Path(path).parent and s!=path] or [s for s in tree if s!=path]
            if len(pool)<2:continue
            rng=random.Random(sha);chosen=rng.sample(pool,min(4,len(pool)));neg=rng.choice(chosen);chosen.append(path);rng.shuffle(chosen)
            system='Select one candidate source path. Return the path only.';prompt=f'Issue: {subject}\nCandidates:\n'+'\n'.join(chosen)
            if len(tok.encode(f'<|system|>{system}<|user|>{prompt}<|assistant|>',add_bos=True))>384:continue
            meta=dict(system=system,prompt=prompt,task='locate_changed_file',lang='en',code_lang='typescript',source=repo,commit=sha)
            put('rl',**meta,kind='path_choice',setup='typescript-path-v1',mock_input='',tests='',expected_output=path)
            put('dpo',**meta,chosen=path,rejected=neg);counts['locate']+=1
        print(repo,counts,flush=True)
    for f in streams.values():f.close()
    (OUT/'history_sources.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':main()
