"""prepare <new fixture.npz> | cuda/ mlx <fixture.npz> <new output.npz>."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import numpy as np
import ce_embed as ce

N=4096
Q=(2,7,20,64); K=(2,7,5,64)

def slice_tensor(file,key,dtype):
    with file.open('rb') as f:
        size=struct.unpack('<Q',f.read(8))[0]; t=json.loads(f.read(size))[key]
        assert t['dtype']==('F16' if dtype=='<f2' else 'F32') and np.prod(t['shape'])>=N
        f.seek(8+size+t['data_offsets'][0]);return np.frombuffer(f.read(N*np.dtype(dtype).itemsize),dtype).copy()

def prepare():
    folder=Path.home()/'Downloads/checkpoint_latest'; opt=folder/'ckpt_optim.safetensors'
    w=slice_tensor(folder/'ckpt_pretrain.safetensors','layer.0.wq.weight','<f2')
    rng=np.random.default_rng(1487)
    d=dict(zip(('x','t','mask','seed','ids','dx'),ce.inputs()))
    d.update(w=w,m=slice_tensor(opt,'m.layer.0.wq','<f4'),v=slice_tensor(opt,'v.layer.0.wq','<f4'),
             grad=rng.normal(0,.017,N).astype('<f2'))
    for name,shape in [('q',Q),('k',K),('val',K),('dy',Q)]: d[name]=rng.normal(0,.5,shape).astype('<f2')
    return d

def mlx(d):
    import mlx.core as mx
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'attention'));from worker import attention
    out,device=ce.mlx_run([d[k] for k in ('x','t','mask','seed','ids','dx')]); ans=dict(zip(ce.SCHEMA,out))
    q,k,v,dy=[mx.array(d[n]).astype(mx.float32) for n in ('q','k','val','dy')];o,l=attention(q,k,v,.125)
    dq,dk,dv=attention(q,k,v,.125,(dy,l,mx.zeros(K),mx.zeros(K)))
    g,w,m,v=[mx.array(d[n]).astype(mx.float32) for n in ('grad','w','m','v')]
    b1,b2=[mx.array(x,mx.float32) for x in (.9,.95)];m=m*b1+g*(1-b1);v=v*b2+g*g*(1-b2)
    # Bias corrections round to 1 in float32 at resume step 684001.
    w=w-.0001*m/(mx.sqrt(v)+1e-8)-(.0001*.1)*w
    ans.update(zip(('attn','lse','dq','dk','dv','master','m','v','weight'),map(np.asarray,(o,l,dq,dk,dv,w,m,v,w.astype(mx.float16)))))
    return ans,device

def cuda(d):
    import cupy as cp
    device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode();assert 'RTX 4090' in device
    assert hashlib.sha256(ce.ELF.read_bytes()).hexdigest()==ce.ELF_HASH
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(['cuobjdump','--extract-elf','all',str(ce.ELF)],cwd=tmp,check=True)
        files={p:p.read_bytes() for p in Path(tmp).glob('*.cubin')};mods={}
        def launch(name,blocks,threads,args,shared=0):
            path,=[p for p,data in files.items() if name.encode()+b'\0' in data];mod=mods.setdefault(path,cp.RawModule(path=str(path)))
            mod.get_function(name)((blocks,),(threads,),args,shared_mem=shared)
        a={k:cp.asarray(v) for k,v in d.items()}; z={key:cp.zeros(shape,dt) for key,(shape,dt) in ce.SCHEMA.items()}
        dims=tuple(map(np.int32,(ce.R,ce.V))); launch('_Z17ce_fwd_bwd_kernelPK6__halfPKiPKfPfPS_ii',ce.R,256,(a['x'],a['t'],a['mask'],z['loss'],z['dlogits'],*dims),1024)
        n=np.uint64(ce.V*ce.D);blocks=(int(n)+255)//256
        launch('_Z22f16_to_f32_seed_kernelPK6__halfPfm',blocks,256,(a['seed'],z['accum'],n));launch('_Z24embed_scatter_add_kernelPK6__halfPKiPfiii',1,256,(a['dx'],a['ids'],z['accum'],*map(np.int32,(ce.R,ce.D,ce.V))))
        launch('_Z21f32_to_f16_add_kernelPKfP6__halfm',blocks,256,(z['accum'],z['tied'],n))
        for key,shape,dt in [('attn',Q,'f2'),('lse',(2,20,7),'f4'),('dq',Q,'f4'),('dk',K,'f4'),('dv',K,'f4')]: z[key]=cp.zeros(shape,dt)
        dims=(*map(np.int32,(2,7,20,5,64)),np.float32(.125));qkv=(a['q'],a['k'],a['val'])
        launch('_Z19gqa_attn_fwd_kernelPK6__halfS1_S1_PS_Pfiiiiif',280,32,(*qkv,z['attn'],z['lse'],*dims))
        launch('_Z19gqa_attn_bwd_kernelPK6__halfS1_S1_S1_PKfPfS4_S4_iiiiif',280,32,(*qkv,a['dy'],z['lse'],z['dq'],z['dk'],z['dv'],*dims))
        z.update(weight=a['w'],master=a['w'].astype('f4'),m=a['m'],v=a['v']);launch('_Z18adamw_fused_kernelP6__halfPfS1_S1_PKS_mfffffi',N//256,256,(z['weight'],z['master'],z['m'],z['v'],a['grad'],np.uint64(N),*map(np.float32,(.0001,.9,.95,1e-8,.1)),np.int32(684001)))
        return {k:v.get() for k,v in z.items()},device

if __name__=='__main__':
    mode=sys.argv[1];fn=Path(sys.argv[2]);
    if mode=='prepare':
        with fn.open('xb') as f: np.savez(f,**prepare())
    else:
        with np.load(fn,allow_pickle=False) as d: out,device={'cuda':cuda,'mlx':mlx}[mode](d)
        with Path(sys.argv[3]).open('xb') as f: np.savez(f,device=device,input_sha=hashlib.sha256(fn.read_bytes()).hexdigest(),**out)
        print(device,sorted(out),flush=True)
