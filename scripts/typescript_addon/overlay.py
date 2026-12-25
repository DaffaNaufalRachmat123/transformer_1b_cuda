"""Non-destructive corpus view for a checkpointed pretrain run."""
import argparse
from pathlib import Path


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ['base','addon','out','checkpoint']:
        ap.add_argument('--'+key,required=True,type=Path)
    ap.add_argument('--min-tokens',type=int,required=True,help='Floor from the current live checkpoint, not an older local snapshot')
    a=ap.parse_args()
    for f in ('ckpt_pretrain.safetensors','ckpt_optim.safetensors','train_state.txt'):
        if not (a.checkpoint/f).is_file() or not (a.checkpoint/f).stat().st_size:
            ap.error('Missing resume file: '+f)
    state=dict(l.split('=',1) for l in (a.checkpoint/'train_state.txt').read_text().splitlines() if '=' in l)
    tokens=int(state.get('tokens_processed',0))
    if tokens<a.min_tokens or int(state.get('step',0))<=0 or int(state.get('tok_fingerprint',0))!=0xef8ebb772c03e8ae:
        ap.error(f'Stale or incompatible checkpoint: tokens={tokens}, step={state.get("step")}')
    links={}
    for bucket in ['english','japanese','code','math','mixed']:
        src=[p for p in (a.base/bucket).glob('*') if p.suffix in ('.txt','.tsv','.jsonl')]
        if not src:ap.error('Empty v8 bucket: '+bucket)
        for p in src:links[Path(bucket)/p.name]=p.resolve(strict=True)
    shards=list((a.addon/'corpus/code').glob('ts_*.txt'))
    if not shards:ap.error('Missing add-on corpus/code/ts_*.txt')
    for p in shards:
        key=Path('code')/p.name
        if key in links:ap.error('Collision: '+str(key))
        links[key]=p.resolve(strict=True)
    if a.out.exists():ap.error('Choose a new output directory (never overwrite a live dataset)')
    a.out.mkdir(parents=True)
    for key,target in links.items():
        dest=a.out/key;dest.parent.mkdir(exist_ok=True);dest.symlink_to(target)
    print(f'{a.out}: {len(links)} shards ({len(shards)} TS). Checkpoint step={state["step"]}, tokens={tokens}.')


if __name__=='__main__':main()
