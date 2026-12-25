// Synchronous, single-threaded CUDA 12 ABI subset for the pinned grad_check only.
// No device code execution: dispatch registered host stubs to CPU reference math.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef _Float16 half;
typedef struct { unsigned x,y,z; } dim3;
static void require(int ok, const char *why) {
    if (!ok) { fprintf(stderr,"CPU shim: unsupported/invalid %s\n",why); exit(78); }
}
static struct { void *p; size_t n; } allocs[96];
static void check_range(const void *p,size_t n) {
    for (unsigned i=0;i<96;i++) if (allocs[i].p) {
        uintptr_t off=(uintptr_t)p-(uintptr_t)allocs[i].p;
        if (off<=allocs[i].n && n<=allocs[i].n-off) return;
    }
    require(0,"device buffer range");
}
int cudaMalloc(void **p,size_t n) {
    require(n>0 && n<=1<<20,"allocation size");
    for (unsigned i=0;i<96;i++) if (!allocs[i].p) {
        *p=malloc(n); require(*p!=NULL,"allocation"); allocs[i].p=*p; allocs[i].n=n; return 0;
    }
    require(0,"allocation slots"); return 1;
}
int cudaFree(void *p) {
    if (!p) return 0;
    for (unsigned i=0;i<96;i++) if (allocs[i].p==p) {free(p); allocs[i].p=NULL; return 0;}
    require(0,"free"); return 1;
}
int cudaMemcpy(void *dst,const void *src,size_t n,int kind) {
    require(kind>=1 && kind<=3,"copy kind");
    if (kind!=2) check_range(dst,n);
    if (kind!=1) check_range(src,n);
    memmove(dst,src,n); return 0;
}
int cudaMemset(void *p,int c,size_t n) {check_range(p,n); memset(p,c,n); return 0;}
int cudaMallocAsync(void **p,size_t n,void *s) {require(!s,"stream"); return cudaMalloc(p,n);}
int cudaFreeAsync(void *p,void *s) {require(!s,"stream"); return cudaFree(p);}
int cudaMemsetAsync(void *p,int c,size_t n,void *s) {require(!s,"stream"); return cudaMemset(p,c,n);}
int cudaDeviceSynchronize(void) {return 0;}
int cudaGetDeviceCount(int *n) {*n=1; return 0;}
int cudaSetDevice(int d) {require(!d,"device"); return 0;}
// The pinned ELF zero-initializes the struct and uses only name and SM for display.
int cudaGetDeviceProperties_v2(char *p,int d) {cudaSetDevice(d);
#ifdef MLX_BRIDGE
    strcpy(p,"experimental MLX / Apple GPU");
#else
    strcpy(p,"experimental CPU (no NVIDIA GPU)");
#endif
    return 0;}
const char *cudaGetErrorString(int e) {return e?"CPU shim error":"success";}

static struct { const void *stub; const char *name; } kernels[128];
static size_t count;
void **__cudaRegisterFatBinary(void *p) {static void *token; (void)p; return &token;}
void __cudaRegisterFatBinaryEnd(void **p) {(void)p;}
void __cudaUnregisterFatBinary(void **p) {(void)p;}
void __cudaRegisterFunction(void **handle,const void *stub,char *symbol,const char *name,
                            int limit,void *tid,void *bid,void *bd,void *gd,void *ws) {
    (void)handle;(void)symbol;(void)limit;(void)tid;(void)bid;(void)bd;(void)gd;(void)ws;
    require(count<128,"kernel registry"); kernels[count].stub=stub; kernels[count++].name=name;
}
static struct { dim3 grid,block; size_t bytes; void *stream; int pending; } cfg;
unsigned __cudaPushCallConfiguration(dim3 g,dim3 b,size_t bytes,void *s) {
    require(!cfg.pending && !s,"launch config"); cfg.grid=g;cfg.block=b;cfg.bytes=bytes;cfg.stream=s;cfg.pending=1;return 0;
}
int __cudaPopCallConfiguration(dim3 *g,dim3 *b,size_t *bytes,void **s) {
    require(cfg.pending,"missing launch config");*g=cfg.grid;*b=cfg.block;*bytes=cfg.bytes;*s=cfg.stream;cfg.pending=0;return 0;
}
#define ARG(T,i) (*(T*)args[i])
#define BUF(T,i,n) ((T*)checked(ARG(void*,i),(n)*sizeof(T)))
static void *checked(void *p,size_t n) {check_range(p,n);return p;}
static int dim(int n) {require(n>0 && n<=4096,"fixture dimension");return n;}
#ifdef MLX_BRIDGE
#include "mlx_bridge.h"
#else
static void rms(void **args,int backward) {
    int k=backward?6:5;
    size_t rows=(size_t)dim(ARG(int,k))*dim(ARG(int,k+1)), d=dim(ARG(int,k+2));
    half *a=BUF(half,0,rows*d), *gamma=BUF(half,1,d);
    half *rs=BUF(half,backward?2:3,rows), *norm=BUF(half,backward?3:4,rows*d);
    half *out=BUF(half,backward?4:2,rows*d);
    float *dg=backward?BUF(float,5,d):NULL;
    for (size_t r=0;r<rows;r++) {
        float lane[256]={0};
        for (size_t j=0;j<d;j++) {
            size_t i=r*d+j; float v=a[i];
            lane[j%256]+=backward?v*(float)gamma[j]*(float)norm[i]:v*v;
        }
        for(int s=128;s;s/=2) for(int i=0;i<s;i++) lane[i]+=lane[i+s];
        float mean=lane[0]/d, inv=backward?(float)rs[r]:1.0f/sqrtf(mean+ARG(float,k+3));
        if (!backward) rs[r]=inv;
        for(size_t j=0;j<d;j++) {
            size_t i=r*d+j; float v=a[i], g=gamma[j];
            if (backward) {float n=norm[i]; out[i]=(v*g-n*mean)*inv; dg[j]+=v*n;}
            else {float n=v*inv; norm[i]=n; out[i]=n*g;}
        }
    }
}
#endif
int cudaLaunchKernel(const void *stub,dim3 grid,dim3 block,void **args,size_t shared,void *stream) {
    require(!stream,"stream"); const char *name=NULL;
    for(size_t i=0;i<count;i++) if(kernels[i].stub==stub) name=kernels[i].name;
    require(name!=NULL,"unregistered stub");
#ifdef MLX_BRIDGE
    if (!strcmp(name,"_Z19gqa_attn_fwd_kernelPK6__halfS1_S1_PS_Pfiiiiif") ||
        !strcmp(name,"_Z19gqa_attn_bwd_kernelPK6__halfS1_S1_S1_PKfPfS4_S4_iiiiif")) {
        int back=strstr(name,"_bwd_")!=NULL, j=back?8:5;
        unsigned b=dim(ARG(int,j)),s=dim(ARG(int,j+1)),h=dim(ARG(int,j+2));
        require(b<=2 && s<=16 && h==20 && ARG(int,j+3)==5 && ARG(int,j+4)==64,"GQA fixture dimensions");
        require(grid.x==b*s*h && grid.y==1 && grid.z==1 && block.x==32 && block.y==1 && block.z==1 && !shared,"GQA geometry");
        uint32_t hdr[]={7u+back,b,s,h,5};float scale=ARG(float,j+5);
        transfer(1,hdr,sizeof hdr);transfer(1,&scale,sizeof scale);
        size_t q=b*s*h*64,kv=q/4,ls=b*h*s;
        size_t sz[]={q*2,kv*2,kv*2,q*2,ls*4,q*4,kv*4,kv*4};
        // dQ overwritten; atomic dK/dV add into the incoming FP32 buffers.
        for(int i=0;i<j;i++) if(i<3 || (back && i!=5)) transfer(1,checked(ARG(void*,i),sz[i]),sz[i]);
        for(int i=back?5:3;i<j;i++) transfer(0,checked(ARG(void*,i),sz[i]),sz[i]);
        return 0;
    }
#endif
    require(block.x==256 && block.y==1 && block.z==1 && grid.z==1,"fixture block geometry");
    int norm_fwd=strstr(name,"rms_norm_forward_kernel")!=NULL;
    int norm_bwd=strstr(name,"rms_norm_backward_kernel")!=NULL;
    require(grid.y==(norm_bwd?2u:1u) && shared==((norm_fwd||norm_bwd)?256*sizeof(float):0),"fixture launch geometry");
    if (norm_fwd||norm_bwd) {int k=norm_bwd?6:5;require(grid.x==(unsigned)(dim(ARG(int,k))*dim(ARG(int,k+1))),"RMS rows");}
#ifdef MLX_BRIDGE
    return mlx_launch(name,args);
#else
    if(!strcmp(name,"_Z23rms_norm_forward_kernelPK6__halfS1_PS_S2_S2_iiif")) rms(args,0);
    else if(!strcmp(name,"_Z24rms_norm_backward_kernelPK6__halfS1_S1_S1_PS_Pfiiif")) rms(args,1);
    else if(!strcmp(name,"_Z25rmsnorm_dgamma_f32_to_f16PKfP6__halfi")) {
        int n=dim(ARG(int,2));float *x=BUF(float,0,n);half *y=BUF(half,1,n);for(int i=0;i<n;i++) y[i]=x[i];
    } else if(!strcmp(name,"_Z21swiglu_forward_kernelPK6__halfS1_PS_S2_i")) {
        int n=dim(ARG(int,4));half *g=BUF(half,0,n),*u=BUF(half,1,n),*y=BUF(half,2,n),*sv=BUF(half,3,n);
        for(int i=0;i<n;i++){float v=u[i], s=v/(1.0f+expf(-v));sv[i]=s;y[i]=(float)g[i]*s;}
    } else if(!strcmp(name,"_Z22swiglu_backward_kernelPK6__halfS1_S1_S1_PS_S2_i")) {
        int n=dim(ARG(int,6));half *dy=BUF(half,0,n),*g=BUF(half,1,n),*u=BUF(half,2,n),*sv=BUF(half,3,n),*dg=BUF(half,4,n),*du=BUF(half,5,n);
        for(int i=0;i<n;i++){float s=sv[i], sig=1.0f/(1.0f+expf(-(float)u[i]));dg[i]=(float)dy[i]*s;du[i]=(float)dy[i]*(float)g[i]*(s+sig*(1.0f-s));}
    } else if(!strcmp(name,"_Z19rope_forward_kernelP6__halfPKfS2_iiiii") || !strcmp(name,"_Z20rope_backward_kernelP6__halfPKfS2_iiiii")) {
        int b=dim(ARG(int,3)),s=dim(ARG(int,4)),h=dim(ARG(int,5)),d=dim(ARG(int,6)),off=ARG(int,7);
        require(off==0 && !(d%2),"RoPE fixture");size_t n=(size_t)b*s*h*d;half *x=BUF(half,0,n);float *c=BUF(float,1,s*d/2),*sn=BUF(float,2,s*d/2);
        int inverse=strstr(name,"backward")!=NULL;
        if (getenv("WRAPPER_TEST_BAD_ROPE")) inverse=0; // negative control
        for(size_t i=0;i<n;i+=2){size_t j=((i/d/h)%s)*(d/2)+(i%d)/2;float a=x[i],v=x[i+1],si=inverse?-sn[j]:sn[j];x[i]=a*c[j]-v*si;x[i+1]=a*si+v*c[j];}
    } else require(0,name);
    return 0;
#endif
}
