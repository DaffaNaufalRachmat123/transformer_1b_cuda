// Exercise the two registered stub names and exact launch argument order from
// the pretrain ELF. Synthetic caller; no trainer or weights in the guest.
#include <stdlib.h>
#include <stdio.h>
#include <unistd.h>
typedef struct {unsigned x,y,z;} dim3;
extern void __cudaRegisterFunction(void**,const void*,char*,const char*,int,void*,void*,void*,void*,void*);
extern int cudaLaunchKernel(const void*,dim3,dim3,void**,size_t,void*);
extern int cudaMalloc(void**,size_t);
static void io(int out,void *buf,size_t n){char *p=buf;while(n){ssize_t z=out?write(3,p,n):read(0,p,n);if(z<=0)exit(2);p+=z;n-=z;}}
int main(void){
    static char *names[]={"_Z19gqa_attn_fwd_kernelPK6__halfS1_S1_PS_Pfiiiiif","_Z19gqa_attn_bwd_kernelPK6__halfS1_S1_S1_PKfPfS4_S4_iiiiif"};
    int b=2,s=7,h=20,kv=5,d=64;float scale=.125f;
    size_t q=b*s*h*d,k=b*s*kv*d,ls=b*h*s;
    size_t size[]={q*2,k*2,k*2,q*2,ls*4,q*4,k*4,k*4,q*2};
    void *p[9];for(int i=0;i<9;i++)cudaMalloc(&p[i],size[i]);
    for(int i=0;i<2;i++)__cudaRegisterFunction(NULL,&names[i],names[i],names[i],0,NULL,NULL,NULL,NULL,NULL);
    void *f[]={p,p+1,p+2,p+8,p+4,&b,&s,&h,&kv,&d,&scale};
    void *g[]={p,p+1,p+2,p+3,p+4,p+5,p+6,p+7,&b,&s,&h,&kv,&d,&scale};
    // Inputs are host-addressable allocations in the synchronous fixture shim.
    for(int i=0;i<8;i++)if(i<4 || i>=6)io(0,p[i],size[i]);
    dim3 grid={b*h*s,1,1},block={32,1,1};
    cudaLaunchKernel(names,grid,block,f,0,NULL);
    cudaLaunchKernel(names+1,grid,block,g,0,NULL);
    io(1,p[8],size[8]);for(int i=4;i<8;i++)io(1,p[i],size[i]);
    return 0;
}
