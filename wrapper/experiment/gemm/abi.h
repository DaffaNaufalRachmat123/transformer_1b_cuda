// CUDA 12 signature subset used by the fixture; host scalar pointer mode.
#pragma once
int cublasGemmEx(void *, int, int, int, int, int, const void *, const void *,
                 int, int, const void *, int, int, const void *, void *, int,
                 int, int, int);
enum { REAL_HALF=2, FAST_16F=74, DEFAULT_ALGO=-1 };
