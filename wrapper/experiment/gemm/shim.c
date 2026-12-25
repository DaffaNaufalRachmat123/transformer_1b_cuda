#include "abi.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

static void fail(const char *why) {fprintf(stderr,"GEMM shim: %s\n",why);exit(78);}
static void pipe_io(int send, void *buf, size_t len) {
    char *p=buf;
    while(len){ssize_t n=send?write(3,p,len):read(0,p,len);if(n<=0)fail("pipe closed");p+=n;len-=n;}
}
int cublasGemmEx(void *handle,int ta,int tb,int m,int n,int k,const void *alpha,
                 const void *a,int at,int lda,const void *b,int bt,int ldb,
                 const void *beta,void *c,int ct,int ldc,int compute,int algo) {
    if(!handle || !alpha || !beta || !a || !b || !c || *(const float*)alpha!=1 ||
       *(const float*)beta!=0 || at!=REAL_HALF || bt!=at || ct!=at || compute!=FAST_16F ||
       algo!=DEFAULT_ALGO || (unsigned)ta>1 || (unsigned)tb>1 || (ta && tb) ||
       lda!=(ta?k:m) || ldb!=(tb?n:k) || ldc!=m) fail("unsupported ABI arguments");
    if(m<1 || n<1 || k<1 || m>4096 || n>4096 || k>4096)fail("fixture dimensions");
    uint32_t h[]={ta,tb,m,n,k}; pipe_io(1,h,sizeof h);
    pipe_io(1,(void*)a,(size_t)m*k*2); pipe_io(1,(void*)b,(size_t)n*k*2);
    pipe_io(0,c,(size_t)m*n*2);return 0;
}
