"""Curate additional non-overlapping JSX subtree repairs from licensed, pinned TSX files."""
import argparse,hashlib,json,os,subprocess
from collections import Counter
from pathlib import Path
from tickets import OUT,BLOCK,BAD,native,eval_repo
from corpus import SKIP

def main():
    args=argparse.ArgumentParser();args.add_argument('--shard',default='component');args.add_argument('--limit',type=int,default=15000);opt=args.parse_args()
    n=native();seen=set();counts=Counter();src=Path('data/ts_v3_cache');catalog=json.loads(Path('sft_train_data/ts_v3_sources.json').read_text())
    def key(s):return hashlib.sha256(s.strip().encode()).digest()
    for name in ('train','eval'):
        for r in map(json.loads,Path(f'sft_train_data/{name}.jsonl').open()):
            if r.get('code_lang') in ('typescript','ts','tsx'):seen.add(key(r['text'].rsplit('<|assistant|>',1)[-1].removesuffix('<|end|>')))
    with (OUT/'sft'/(opt.shard+'_train.jsonl')).open('x') as out, subprocess.Popen(['node','scripts/typescript_addon/blocks.cjs'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=dict(os.environ,TS_COMPILER=str(Path('data/ts_post_cache/tooling/node_modules/typescript').resolve()))) as ast:
        try:
            for repo,meta in sorted(catalog.items()):
                if eval_repo(repo) or not meta['counts']:continue
                p=src/(repo.replace('/','_')+'.git');rev=meta['revision'];base=['git','--git-dir='+str(p)];root=Path('data/ts_sft_v3/licenses');notices=list(root.glob(p.stem+'_LICENSE*'));license_text='\n'.join(x.read_text(errors='replace') for x in notices).lower()
                lic='MIT' if 'permission is hereby granted' in license_text else 'Apache-2.0' if 'apache license' in license_text else None
                if not lic:continue
                entries=subprocess.check_output(base+['ls-tree','-r','-l',rev],text=True).splitlines()
                with subprocess.Popen(base+['cat-file','--batch'],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as git:
                    try:
                        for line in entries:
                            hdr,_,path=line.partition('\t');parts=hdr.split()
                            if not path.endswith('.tsx') or SKIP.search(path) or BLOCK.search(path) or not parts[-1].isdigit() or not 150<int(parts[-1])<80000:continue
                            git.stdin.write((parts[2]+'\n').encode());git.stdin.flush();size=int(git.stdout.readline().split()[-1]);text=git.stdout.read(size).decode(errors='replace');git.stdout.read(1)
                            if BAD.search(text) or BLOCK.search(text):continue
                            ast.stdin.write(json.dumps({'path':path,'text':text})+'\n');ast.stdin.flush();regions=json.loads(ast.stdout.readline());spans=[]
                            for a,b,t,ctx,answer in sorted(regions,key=lambda v:(v[2]!='restore_jsx',v[1]-v[0])):
                                if t!='restore_jsx' or key(answer) in seen or any(a<e and s<b for s,e in spans):continue
                                chat=f'<|system|>Return only the missing JSX subtree.<|user|>Complete the component excerpt from {path}.\n{ctx}<|assistant|>{answer}<|end|>'
                                if n(chat.encode())>1024:continue
                                seen.add(key(answer));spans.append((a,b));counts[repo]+=1
                                out.write(json.dumps(dict(text=chat,lang='en',family='coding',code_lang='tsx',objective='restore_jsx',repo=repo,license=lic,source=repo,commit=rev,path=path,task=f'{repo}:{parts[2]}:{a}:{b}'),ensure_ascii=False)+'\n')
                                if sum(counts.values())>=opt.limit:return
                    finally:git.stdin.close()
        finally:ast.stdin.close();print(dict(counts),flush=True)
if __name__=='__main__':main()
