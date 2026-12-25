// Private fixture RPC: little-endian Linux amd64 -> macOS arm64. fd 3 is the
// Docker stdout pipe; normal harness output travels separately on stderr.
#include <unistd.h>
static void transfer(int sending,void *p,size_t n) {
    char *at=p;
    while(n) {ssize_t k=sending?write(3,at,n):read(0,at,n);require(k>0,"MLX pipe");at+=k;n-=(size_t)k;}
}
static int mlx_launch(const char *name,void **args) {
    static const char *const names[]={
        "_Z23rms_norm_forward_kernelPK6__halfS1_PS_S2_S2_iiif",
        "_Z24rms_norm_backward_kernelPK6__halfS1_S1_S1_PS_Pfiiif",
        "_Z25rmsnorm_dgamma_f32_to_f16PKfP6__halfi",
        "_Z21swiglu_forward_kernelPK6__halfS1_PS_S2_i",
        "_Z22swiglu_backward_kernelPK6__halfS1_S1_S1_PS_S2_i",
        "_Z19rope_forward_kernelP6__halfPKfS2_iiiii",
        "_Z20rope_backward_kernelP6__halfPKfS2_iiiii"};
    unsigned op=0;while(op<7 && strcmp(names[op],name)) op++;require(op<7,name);
    uint32_t shape[5]={op,1,1,1,1};float eps=0;
    size_t sizes[6]={0}; unsigned inputs=0,outputs=0;
    if(op<2){int k=op?6:5; shape[1]=dim(ARG(int,k));shape[2]=dim(ARG(int,k+1));shape[4]=dim(ARG(int,k+2));eps=ARG(float,k+3);
        size_t rows=(size_t)shape[1]*shape[2],d=shape[4],n=rows*d;
        sizes[0]=2*n;sizes[1]=2*d;
        if(!op){sizes[2]=2*n;sizes[3]=2*rows;sizes[4]=2*n;inputs=3;outputs=28;}
        else {sizes[2]=2*rows;sizes[3]=2*n;sizes[4]=2*n;sizes[5]=4*d;inputs=47;outputs=48;}
    } else if(op<=4){unsigned cnt=op==2?2:op==3?4:6;shape[4]=dim(ARG(int,cnt));
        for(unsigned i=0;i<cnt;i++) sizes[i]=shape[4]*(op==2 && !i?4u:2u);
        inputs=op==2?1:op==3?3:15;outputs=op==2?2:op==3?12:48;
    } else {for(int i=1;i<=4;i++) shape[i]=dim(ARG(int,i+2));require(ARG(int,7)==0 && !(shape[4]%2),"RoPE fixture");
        sizes[0]=(size_t)2*shape[1]*shape[2]*shape[3]*shape[4];sizes[1]=sizes[2]=2*shape[2]*shape[4];inputs=7;outputs=1;
    }
    transfer(1,shape,sizeof(shape));transfer(1,&eps,4);
    for(int pass=0;pass<2;pass++)for(int i=0;i<6;i++)if((pass?outputs:inputs)&(1u<<i))
        transfer(!pass,checked(ARG(void*,i),sizes[i]),sizes[i]);
    return 0;
}
