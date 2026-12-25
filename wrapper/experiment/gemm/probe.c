#include "abi.h"
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

// Oracle indexes logical row-major matrices, independent of the worker's
// column-major decoding. Dyadic products/sums are exact in float32 here.
static uint32_t seed=17;
static float sample(void){seed=1664525u*seed+1013904223u;return ((int)(seed>>28)-8)/16.f;}
static void test(const char *name,int m,int n,int k,int ta,int tb,int precision){
    _Float16 *a=malloc(2ul*m*k),*b=malloc(2ul*k*n),*c=malloc(2ul*m*n);
    if(!a||!b||!c) exit(2);
    for(int i=0;i<m*k;i++)a[i]=precision?1:sample();
    for(int i=0;i<k*n;i++)b[i]=precision?(i==0?2048:i==k-1?-2048:1):sample();
    memset(c,0xff,2ul*m*n);float one=1,zero=0;
    // Same row->column operand reversal and LDs as cuda_ops.cu::matmul.
    cublasGemmEx(&seed,tb,ta,n,m,k,&one,b,REAL_HALF,tb?k:n,a,REAL_HALF,ta?m:k,
                 &zero,c,REAL_HALF,n,FAST_16F,DEFAULT_ALGO);
    for(int i=0;i<m;i++)for(int j=0;j<n;j++){
        double sum=0;for(int t=0;t<k;t++)sum+=(double)a[ta?t*m+i:i*k+t]*(double)b[tb?j*k+t:t*n+j];
        _Float16 ref=(_Float16)sum;
        // Compare values (including detection of NaN), not the sign of zero.
        if(c[i*n+j]!=ref){fprintf(stderr,"MISMATCH %s [%d,%d] got=%g expected=%g\n",name,i,j,(double)c[i*n+j],(double)ref);exit(1);}
    }
    fprintf(stderr,"PASS %s [%d,%d,%d] (%d outputs)\n",name,m,n,k,m*n);
    free(a);free(b);free(c);
}
int main(void){
    test("layout-NN",5,7,11,0,0,0);test("layout-TN",5,7,11,1,0,0);test("layout-NT",5,7,11,0,1,0);
    test("cancellation",1,1,3,0,0,1);
    test("KV-forward",7,320,1280,0,0,0);test("KV-dweight",1280,320,7,1,0,0);
    test("FFN-dinput",3,1280,3584,0,1,0);return 0;
}
