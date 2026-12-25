"""Reconcile a published bulk shard with ticket reservations that arrived after collection."""
import gzip,hashlib,json,sys,tempfile
from collections import Counter
from pathlib import Path
from corpus import CACHE,META,ROOT,digest

def main(marker):
    f=META/marker;m=json.loads(f.read_text());reserved=set((CACHE/'ticket-repos.txt').read_text().splitlines());counts=Counter();docs=Counter();removed=Counter();paths={n:next(ROOT.glob('code_*/'+n)) for n in m['shards']}
    with tempfile.TemporaryDirectory(dir=META) as d:
        tmp=Path(d);inputs={k:v.open('rb') for k,v in paths.items()};outputs={k:(tmp/k).open('wb') for k in paths};prov=META/m['provenance']
        try:
            with gzip.open(prov,'rt') as src,gzip.open(tmp/prov.name,'wt',compresslevel=1) as dst:
                for line in src:
                    r=json.loads(line);k=r['shard'];parts=[]
                    for b in inputs[k]:
                        if b==b'<|endoftext|>\n':break
                        parts.append(b)
                    else:raise ValueError('Premature EOF: '+k)
                    text=b''.join(parts);assert digest(text).hex()==r['sha256'];ext=r['path'].split('.')[-1].lower()
                    if r['repo'].lower() in reserved:removed[ext]+=r['tokens'];continue
                    outputs[k].write(text+b'<|endoftext|>\n');dst.write(line);counts[ext]+=r['tokens'];docs[ext]+=1
            assert not any(s.read(1) for s in inputs.values())
        finally:
            for s in (*inputs.values(),*outputs.values()):s.close()
        if removed:
            assert all((tmp/k).stat().st_size for k in paths)
            for k,path in paths.items():
                with (tmp/k).open('rb') as src:h=hashlib.file_digest(src,'sha256').hexdigest()
                if h!=m['shards'][k]:(tmp/k).replace(path);m['shards'][k]=h
            m.update(tokens=dict(counts),documents=dict(docs));(tmp/prov.name).replace(prov);(tmp/f.name).write_text(json.dumps(m,indent=2)+'\n');(tmp/f.name).replace(f)
        print('Excluded late reservations:',dict(removed),'tokens')
if __name__=='__main__':main(sys.argv[1])
