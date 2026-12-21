// Weighted ridge sufficient statistics. One block per entry in [X'WX | X'Wy].
// z is feature-major with the target in its last row. Launch with 128 lanes.
extern "C" __global__ void gram(const float *z, const float *w, float *a, int n, int d) {
    const int k = blockIdx.x, i = k / (d+1), j = k % (d+1), b = blockIdx.y;
    const int lane = threadIdx.x;
    __shared__ float sum[128];
    float v = 0.0f;
    for (int r = lane; r < n; r += 128)
        v += w[b*n+r] * z[i*n+r] * z[j*n+r];
    sum[lane] = v;
    __syncthreads();
    for (int step = 64; step > 0; step >>= 1) {
        if (lane < step) sum[lane] += sum[lane+step];
        __syncthreads();
    }
    if (!lane) a[b*d*(d+1)+k] = sum[0] + ((i == j && i > 0) ? 48.0f : 0.f);
}

// Each small SPD system is solved by cooperative Gauss-Jordan elimination.
extern "C" __global__ void fit(float *a, float *out, int d) {
    __shared__ float t[32][33];
    const int b = blockIdx.x, j = threadIdx.x, step = d+1;
    a += b*d*step;
    for (int i = 0; i < d; ++i)
        if (j <= d) t[i][j] = a[i*step+j];
    __syncthreads();
    for (int r = 0; r < d; ++r) {
        const float diag = t[r][r];
        __syncthreads();
        if (j <= d) t[r][j] /= diag;
        __syncthreads();
        // Preserve the pivot column until all rows have used it.
        if (j <= d && j != r)
            for (int i = 0; i < d; ++i)
                if (i != r) t[i][j] -= t[i][r]*t[r][j];
        __syncthreads();
        if (j < d && j != r) t[j][r] = 0.f;
        __syncthreads();
    }
    if (j < d) out[b*d+j] = t[j][d];
}
