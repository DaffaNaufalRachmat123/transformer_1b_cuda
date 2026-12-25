"""Add historical edits plus AST-derived multiline SFT, source-balanced and BPE capped."""
import ctypes,hashlib,json,os,re,subprocess,tempfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from mine_history import git,SKIP
from merge_posttrain import HERE,prompt,qhash,h,inventory,heldout

OUT=Path('data/ts_sft_v3');DATA=Path('sft_train_data')
EXCLUDE=re.compile(r'(?i)(?:^|/)(?:vendor|node_modules|generated|third[_-]?party|snapshots?|fixtures?|baselines?|testcases|conformance|playgrounds?|dist|build|temp|locales|translations)(?:/|$)|\.d\.ts$|\.generated\.|CHANGELOG')
DISCARD=re.compile(r'(?i)@generated|auto[- ]generated|do not edit|SPDX-License-Identifier:\s*(?!MIT\b|Apache-2.0\b)\S|<\||BEGIN [A-Z ]*PRIVATE KEY')
def key(s):return hashlib.sha256(s.encode()).hexdigest()


def main():
    OUT.mkdir();(OUT/'sft').mkdir();(OUT/'licenses').mkdir();seen=set();answers=set();blocked=set();tot=Counter();answer_tokens=Counter();sources={}
    for stage in ('sft','dpo','rl'):
        for f in inventory(stage):
            if heldout(f):
                for row in map(json.loads,f.open()):blocked.add(qhash(prompt(row)))
    for r in map(json.loads,(DATA/'train.jsonl').open()):
        if r.get('code_lang') in ('typescript','tsx','ts'):seen.add(qhash(prompt(r)));answers.add(key(r['text'].rsplit('<|assistant|>',1)[-1].removesuffix('<|end|>').strip()))
    with ExitStack() as stack:
        tmp=Path(stack.enter_context(tempfile.TemporaryDirectory()));so=tmp/'len.so';subprocess.run(['c++','-O2','-std=c++17','-shared','-fPIC','-Ibpe',HERE/'length_api.cpp','bpe/bpe_tokenizer.cpp','-o',so],check=True);lib=ctypes.CDLL(str(so));lib.bpe_length.argtypes=[ctypes.c_char_p,ctypes.c_size_t];assert lib.init_bpe(b'bpe_v9.bin')
        ast=stack.enter_context(subprocess.Popen(['node',HERE/'blocks.cjs'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=dict(os.environ,TS_COMPILER=str(Path('data/ts_post_cache/tooling/node_modules/typescript').resolve()))));stack.callback(ast.stdin.close)
        out=stack.enter_context((OUT/'sft/train.jsonl').open('x'))
        for p in sorted(Path('data/ts_v3_cache').glob('*.git')):
            if subprocess.run(['git','--git-dir='+str(p),'rev-parse','-q','--verify','HEAD'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode:continue
            repo=git(p,'config','--get','remote.origin.url').strip().removeprefix('https://github.com/').removesuffix('.git');tip=git(p,'rev-parse','HEAD').strip();counts=Counter();sources[repo]={'revision':tip,'counts':counts};root=git(p,'ls-tree','--name-only',tip).splitlines();licenses=[s for s in root if re.fullmatch(r'(?i)(license|licence|notice|thirdpartynotices)([.\-][\w.-]+)?',s)]
            if not any(n.lower().startswith(('license','licence')) and re.search(r'permission is hereby granted, free of charge, to any person obtaining|apache license\s+version 2\.0',git(p,'show',tip+':'+n),re.I) for n in licenses):continue
            for n in licenses:(OUT/'licenses'/(p.stem+'_'+n)).write_text(git(p,'show',tip+':'+n))
            def emit(path,sha,task,question,answer):
                lang='tsx' if path.endswith('.tsx') else 'typescript';k=qhash(question);ak=key(answer.strip())
                if k in seen or k in blocked or ak in answers or SKIP.search(question+answer) or DISCARD.search(question+answer):return False
                system='Return only the requested TypeScript or TSX code.';chat=f'<|system|>{system}<|user|>{question}<|assistant|>{answer}<|end|>';b=chat.encode()
                if lib.bpe_length(b,len(b))>1024:return False
                seen.add(k);answers.add(ak);out.write(json.dumps(dict(text=chat,family='coding',lang='en',code_lang=lang,task=task,path=path,source=repo,commit=sha),ensure_ascii=False)+'\n');counts[task+'_'+lang]+=1;tot[lang]+=1;v=answer.encode();answer_tokens[lang]+=lib.bpe_length(v,len(v));return True
            log=git(p,'log','--min-parents=1','--no-merges','--no-renames','--no-ext-diff','--no-color','--format=%x1e%H%x1f%s','-U4','-p','-n','900',tip,'--','*.ts','*.tsx',':(exclude)**/baselines/**',':(exclude)**/cases/**')
            for chunk in log.split('\x1e')[1:]:
                head,_,body=chunk.partition('\n');sha,sub=head.split('\x1f',1)
                if not 12<=len(sub)<=240 or SKIP.search(sub) or re.search(r'(?i)^(?:release|docs|chore|ci|style|build|bump|merge)|prettier|version packages|update snapshots',sub):continue
                patches=re.split(r'^diff --git a/.*? b/',body,flags=re.M)[1:];
                if len(patches)>10:continue
                for patch in patches:
                    path=patch.split('\n',1)[0];
                    if EXCLUDE.search(path) or not path.endswith(('.ts','.tsx')) or 'file mode' in patch[:100]:continue
                    for hun in re.split(r'^@@ [^\n]* @@[^\n]*\n',patch,flags=re.M)[1:][:4]:
                        ls=[l for l in hun.splitlines() if l and l[0] in ' +-'];before='\n'.join(l[1:] for l in ls if l[0]!='+');after='\n'.join(l[1:] for l in ls if l[0]!='-');
                        if 40<min(len(before),len(after)) and max(len(before),len(after))<2000 and before.split()!=after.split() and re.search(r'(?m)^[+-]\s*(?![*/\s])\S',hun):emit(path,sha,'historical_edit',f'Task: {sub}\nFile: {path}\nRevise this excerpt:\n{before}',after)
            del log
            raw=git(p,'ls-tree','-r','-l',tip);files=[]
            for line in raw.splitlines():
                meta,_,path=line.partition('\t');parts=meta.split()
                if not path.endswith(('.tsx','.ts')) or EXCLUDE.search(path) or not parts[-1].isdecimal() or not 120<int(parts[-1])<80000 or SKIP.search(path):continue
                if re.search(r'(?i)^(?:tests/cases/|tests/baselines/)|/reftests/',path):continue
                files.append((key(path),path,parts[2]))
            proc=subprocess.Popen(['git','--git-dir='+str(p),'cat-file','--batch'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
            try:
                for _,path,oid in sorted(files):
                    lang='tsx' if path.endswith('.tsx') else 'typescript'
                    if counts['restore_jsx_'+lang]+counts['restore_function_body_'+lang]>=1800:continue
                    proc.stdin.write((oid+'\n').encode());proc.stdin.flush();size=int(proc.stdout.readline().split()[-1]);text=proc.stdout.read(size).decode('utf8','replace');proc.stdout.read(1)
                    if DISCARD.search(text) or max(map(len,text.splitlines()),default=0)>1100:continue
                    ast.stdin.write(json.dumps({'path':path,'text':text})+'\n');ast.stdin.flush();regions=json.loads(ast.stdout.readline());selected=[]
                    for a,b,t,context,answer in sorted(regions,key=lambda r:(r[2]!='restore_jsx',key(str(r[0])+path))):
                        if len(selected)>=3:break
                        if any(a<e and s<b for s,e in selected):continue
                        if emit(path,tip,t,f'Restore the missing {"JSX subtree" if t=="restore_jsx" else "function body"} in {path}.\n{context}',answer):selected.append((a,b))
            finally:proc.stdin.close();proc.stdout.close();proc.wait()
            print(repo,dict(counts),flush=True)
    (OUT/'sources.json').write_text(json.dumps(sources,indent=2)+'\n');(OUT/'answer_tokens.json').write_text(json.dumps(answer_tokens,indent=2)+'\n');print('New rows:',tot)

if __name__=='__main__':main()
