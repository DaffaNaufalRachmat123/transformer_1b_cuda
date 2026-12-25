"""Reserve all known upstream ticket repos before publishing arbitrary-date snapshots."""
from pathlib import Path
import json
import sys
import pyarrow.parquet as pq
from corpus import CACHE

def main():
    repos=set()
    for f in [*CACHE.glob('v21-*.parquet'),*CACHE.glob('prs-*.parquet')]:
        if '--available' in sys.argv:
            with f.open('rb') as stream:
                stream.seek(-4,2)
                if stream.read()!=b'PAR1':continue
        repos.update(r.lower() for r in pq.read_table(f,columns=['repo']).column(0).to_pylist() if r)
    for f in Path('data/code11_post').glob('*/*.jsonl'):
        with f.open() as rows:repos.update(json.loads(l)['repo'].lower() for l in rows)
    path=CACHE/'ticket-repos.txt';tmp=path.with_suffix('.tmp');tmp.write_text('\n'.join(sorted(repos))+'\n');tmp.replace(path)
    print('Reserved',len(repos),'repositories')
if __name__=='__main__':main()
