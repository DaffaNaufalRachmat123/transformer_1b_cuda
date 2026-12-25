"""Build an additive TS release from pinned public archives. Run in repo root."""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import tarfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from bpe_reference import BPEReference


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_row(stream, **row):
    stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=Path('data/ts_addon_v1'))
    ap.add_argument('--cache', type=Path, default=Path('data/ts_source_cache'))
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    args.cache.mkdir(parents=True, exist_ok=True)
    for d in ['corpus/code', 'sft', 'licenses', 'metadata']:
        (out / d).mkdir(parents=True)
    tok = BPEReference()
    seen = set()
    stats = {}
    meta = (out / 'metadata/documents.jsonl').open('w')
    for line in (HERE/'sources.tsv').read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        role, repo, ref, root = line.split()
        archive = args.cache/(ref + '.tar.gz')
        if not archive.exists():
            part = archive.with_suffix('.part')
            subprocess.run(['curl','--retry','3','-fsSL',f'https://codeload.github.com/{repo}/tar.gz/{ref}','-o',str(part)], check=True)
            part.rename(archive)
        slug = repo.replace('/', '_')
        counts = Counter()
        with tarfile.open(archive) as tar:
            members = {m.name.partition('/')[2]: m for m in tar if m.isfile()}
            get = lambda p: tar.extractfile(members[p]).read().decode('utf-8-sig')
            notices = [p for p in members if ('/' not in p or p=='pkgs/core/LICENSE.md') and re.fullmatch(r'(?i)(licen[sc]e|notice|thirdpartynotices)(\.(md|txt))?', Path(p).name)]
            if not any('permission is hereby granted' in get(p).lower() for p in notices):
                raise ValueError('Expected MIT root license: '+repo)
            for p in notices:
                (out/'licenses'/(slug+'_'+p.replace('/','_'))).write_text(get(p))
            shard = out/'corpus/code'/('ts_'+slug+'.txt')
            target = shard if role == 'corpus' else out/'sft'/'train.jsonl'
            with target.open('a') as stream:
                for path in sorted(members):
                    if not path.startswith(root+'/') or members[path].size > 96000:
                        continue
                    if role == 'exercise':
                        if not path.endswith('/.meta/proof.ci.ts'):
                            continue
                        folder = path.split('/.meta/')[0]
                        spec = folder+'/.docs/instructions.md'
                        if spec not in members:
                            continue
                    elif not path.endswith(('.ts','.tsx')) or path.endswith('.d.ts'):
                        continue
                    if re.search(r'(?i)(?:^|/)(?:node_modules|dist|build|vendor|third[_-]?party|fixtures?|__snapshots__|generated|testData|baseline[s]?)(?:/|$)|\.generated\.', path):
                        continue
                    try:
                        text = get(path).replace('\r\n','\n').strip()
                    except UnicodeError:
                        continue
                    if not 80 <= len(text) or max(map(len,text.splitlines()))>1100 or re.search(r'(?i)@generated|auto[- ]generated|do not edit|SPDX-License-Identifier:\s*(?!MIT\b)\S|<\|',text):
                        continue
                    key = digest(text.encode())
                    if key in seen:
                        continue
                    if role == 'corpus':
                        doc = f'// {repo}/{path}\n{text}\n<|endoftext|>\n'
                        stream.write(doc)
                        counts['bytes'] += len(doc.encode())
                        counts[Path(path).suffix] += 1
                    else:
                        system = 'You are a TypeScript engineer. Return only the requested code.'
                        if role == 'exercise':
                            prompt = get(spec).strip()+'\nImplement the TypeScript module for '+folder.split('/')[-1]+'.'
                            answer = text
                        else:
                            lines = text.splitlines()
                            candidates = [i for i,v in enumerate(lines) if re.search(r'\breturn .+|^\s*(?:const|let) \w+\s*=.+|^\s*if \(.+\)',v) and not v.lstrip().startswith(('*','//')) and 10<len(v)<170]
                            if not candidates:
                                continue
                            i = candidates[int(key[:8],16)%len(candidates)]
                            snippet='\n'.join(lines[max(0,i-14):i]+['/* MISSING LINE */']+lines[i+1:i+15])
                            prompt = f'Restore the missing line in {path}.\n```typescript\n{snippet}\n```'
                            answer = lines[i]
                        chat = f'<|system|>{system}<|user|>{prompt}<|assistant|>{answer}<|end|>'
                        if len(chat)>6500 or len(tok.encode(chat,add_bos=True))>1024:
                            continue
                        write_row(stream, text=chat, family='coding', code_lang='tsx' if path.endswith('.tsx') else 'typescript', lang='en', task='implementation' if role=='exercise' else 'restore_line',source=repo,path=path)
                        counts['rows'] += 1
                    seen.add(key)
                    write_row(meta,stage=role,repo=repo,commit=ref,path=path,source_sha256=key)
            if not counts:
                raise ValueError('Empty selection: '+repo)
            stats[repo]=dict(counts,commit=ref,role=role)
            print(repo,dict(counts),flush=True)
    meta.close()
    (out/'metadata/sources.json').write_text(json.dumps(stats,indent=2)+'\n')


if __name__=='__main__':
    main()
