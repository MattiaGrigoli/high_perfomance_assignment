// optimized version of correlation with optimized kernel correlation
#include <stdlib.h>
#include <chrono>
#include <stdio.h>
#include <unistd.h>
#include <string.h>
#include <math.h>
#include <cuda_runtime.h>

extern "C"
{
#include <polybench.h>
}

#include "correlation.h"
#undef __restrict__

static void gpuErrchk(cudaError_t err)
{
    if (err != cudaSuccess)
    {
        fprintf(stderr, "CUDA Error: %s\n",
                cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}

static void init_array(int m,
                       int n,
                       DATA_TYPE *float_n,
                       DATA_TYPE POLYBENCH_2D(data, M, N, m, n))
{
    int i, j;

    *float_n = 1.2;

    for (i = 0; i < m; i++)
        for (j = 0; j < n; j++)
            data[i][j] = ((DATA_TYPE)i * j) / M;
}

static void print_array(int m,
                        DATA_TYPE POLYBENCH_2D(symmat, M, M, m, m))

{
    int i, j;

    for (i = 0; i < m; i++)
        for (j = 0; j < m; j++)
        {
            fprintf(stderr, DATA_PRINTF_MODIFIER, symmat[i][j]);
            if ((i * m + j) % 20 == 0)
                fprintf(stderr, "\n");
        }
    fprintf(stderr, "\n");
}

// I kernel mean e stddev sono stati uniti, testare performance → leggermente migliorata

__global__ void kernel_mean_stddev(
    int m,
    int n,
    DATA_TYPE float_n,
    const DATA_TYPE (*__restrict__ data)[M], // Nota: M colonne (usa [N] solo se la matrice è trasposta)
    DATA_TYPE *__restrict__ mean,
    DATA_TYPE *__restrict__ stddev)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    const DATA_TYPE eps = 0.1f;

    if (j < m)
    {
        DATA_TYPE inv_n = (DATA_TYPE)1.0 / float_n;

        // 1. Calcolo della media
        DATA_TYPE sum = 0.0;
#pragma unroll 4 // remove the 4?
        for (int i = 0; i < n; i++)
        {
            sum += data[i][j];
        }
        DATA_TYPE mu = sum * inv_n;
        mean[j] = mu;

        // 2. Calcolo della deviazione standard usando 'mu' già nei registri
        DATA_TYPE sq_sum = 0.0;
#pragma unroll 4
        for (int i = 0; i < n; i++)
        {
            DATA_TYPE diff = data[i][j] - mu;
            sq_sum += diff * diff;
        }

        DATA_TYPE s = sqrt(sq_sum * inv_n);
        if (s <= eps)
            s = 1.0;

        stddev[j] = s;
    }
}

__global__ void kernel_normalize(
    int m,
    int n,
    DATA_TYPE float_n,
    DATA_TYPE (*__restrict__ data)[N],
    const DATA_TYPE *__restrict__ mean,
    const DATA_TYPE *__restrict__ stddev)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < n && j < m)
    {
        data[i][j] -= mean[j];

        data[i][j] /= sqrt(float_n) * stddev[j];
    }
}

__global__ void kernel_corr(
    int m,
    int n,
    const DATA_TYPE (*__restrict__ data)[N],
    DATA_TYPE (*__restrict__ symmat)[M])
{
    // if outside the upper triangular matrix, return
    if (blockIdx.y > blockIdx.x)
        return;

    const int j2 = blockIdx.x * blockDim.x + threadIdx.x; // not used, replace with col_j1/2?
    const int j1 = blockIdx.y * blockDim.y + threadIdx.y;

    __shared__ DATA_TYPE tile_j1[16][17]; // padding to avoid bank conflicts
    __shared__ DATA_TYPE tile_j2[16][17]; // shared memory for the two column vectors
    DATA_TYPE sum = 0.0;

    // writing in shared memory
    for (int t = 0; t < n; t += 16) // check if right
    {
        int row = t + threadIdx.y;
        int col_j1 = blockIdx.y * blockDim.x + threadIdx.x; // column index for j1
        int col_j2 = blockIdx.x * blockDim.x + threadIdx.x; // check this part (x?)

        // if inside the matrix, load data into shared memory, else load 0.0
        tile_j1[threadIdx.y][threadIdx.x] = (row < n && col_j1 < m) ? data[row][col_j1] : 0.0; // load the j1 column vector into shared memory
        tile_j2[threadIdx.y][threadIdx.x] = (row < n && col_j2 < m) ? data[row][col_j2] : 0.0;

        __syncthreads();

#pragma unroll
        // compute the dot product of the two column vectors
        for (int k = 0; k < 16; k++)
        {
            sum += tile_j1[k][threadIdx.y] * tile_j2[k][threadIdx.x]; // use the shared memory to compute the dot product
        }
        __syncthreads();
    }

    // write the result to the output matrix
    if (j1 < m && j2 < m)
        symmat[j1][j2] = (j1 == j2) ? 1.0f : sum;

    // write the symmetric value in the lower triangular part of the matrix
    if (blockIdx.y < blockIdx.x)
    {
        tile_j1[threadIdx.y][threadIdx.x] = sum; // store the computed value in shared memory
        __syncthreads();

        int r = blockIdx.x * 16 + threadIdx.y; // row of output
        int c = blockIdx.y * 16 + threadIdx.x; // column of output (consecutive)
        if (r < m && c < m)
            symmat[r][c] = tile_j1[threadIdx.x][threadIdx.y];
        //is the traspose done? 
    }
}
/* Main computational kernel. The whole function will be timed,
   including the call and return. */
static void kernel_correlation_gpu(int m, int n,
                                   DATA_TYPE float_n,
                                   DATA_TYPE POLYBENCH_2D(data, M, N, m, n),
                                   DATA_TYPE POLYBENCH_2D(symmat, M, M, m, m),
                                   DATA_TYPE POLYBENCH_1D(mean, M, m),
                                   DATA_TYPE POLYBENCH_1D(stddev, M, m))
{
#define sqrt_of_array_cell(x, j) sqrt(x[j])

    /* Determine mean of column vectors of input data matrix */
    int threadsPerBlock = 256;
    int blocksPerGrid = (m + threadsPerBlock - 1) / threadsPerBlock;

    kernel_mean_stddev<<<blocksPerGrid, threadsPerBlock>>>(m, n, float_n, data, mean, stddev);
    gpuErrchk(cudaGetLastError());
    // gpuErrchk(cudaDeviceSynchronize());

    /* Center and reduce the column vectors. */
    dim3 block(16, 16);
    dim3 grid((m + block.x - 1) / block.x, (n + block.y - 1) / block.y);
    kernel_normalize<<<grid, block>>>(m, n, float_n, data, mean, stddev);
    gpuErrchk(cudaGetLastError());
    // gpuErrchk(cudaDeviceSynchronize());

    /* Calculate the m * m correlation matrix. */
    dim3 blockCorr(16, 16);
    dim3 gridCorr((m + blockCorr.x - 1) / blockCorr.x, (m + blockCorr.y - 1) / blockCorr.y);
    kernel_corr<<<gridCorr, blockCorr>>>(m, n, data, symmat);
    gpuErrchk(cudaGetLastError());
    // gpuErrchk(cudaDeviceSynchronize());
}

static void kernel_correlation_host(int m, int n,
                                    DATA_TYPE float_n,
                                    DATA_TYPE POLYBENCH_2D(data, M, N, m, n),
                                    DATA_TYPE POLYBENCH_2D(symmat, M, M, m, m),
                                    DATA_TYPE POLYBENCH_1D(mean, M, m),
                                    DATA_TYPE POLYBENCH_1D(stddev, M, m))
{
    int i, j, j1, j2;

    DATA_TYPE eps = 0.1f;

#define sqrt_of_array_cell(x, j) sqrt(x[j])

    /* Determine mean of column vectors of input data matrix */
    for (j = 0; j < _PB_M; j++)
    {
        mean[j] = 0.0;
        for (i = 0; i < _PB_N; i++)
            mean[j] += data[i][j];
        mean[j] /= float_n;
    }
    /* Determine standard deviations of column vectors of data matrix. */
    for (j = 0; j < _PB_M; j++)
    {
        stddev[j] = 0.0;
        for (i = 0; i < _PB_N; i++)
            stddev[j] += (data[i][j] - mean[j]) * (data[i][j] - mean[j]);
        stddev[j] /= float_n;
        stddev[j] = sqrt_of_array_cell(stddev, j);
        /* The following in an inelegant but usual way to handle
           near-zero std. dev. values, which below would cause a zero-
           divide. */
        stddev[j] = stddev[j] <= eps ? 1.0 : stddev[j];
    }

    /* Center and reduce the column vectors. */
    for (i = 0; i < _PB_N; i++)
        for (j = 0; j < _PB_M; j++)
        {
            data[i][j] -= mean[j];
            data[i][j] /= sqrt(float_n) * stddev[j];
        }

    /* Calculate the m * m correlation matrix. */
    for (j1 = 0; j1 < _PB_M - 1; j1++)
    {
        symmat[j1][j1] = 1.0;
        for (j2 = j1 + 1; j2 < _PB_M; j2++)
        {
            symmat[j1][j2] = 0.0;
            for (i = 0; i < _PB_N; i++)
                symmat[j1][j2] += (data[i][j1] * data[i][j2]);
            symmat[j2][j1] = symmat[j1][j2];
        }
    }
    symmat[_PB_M - 1][_PB_M - 1] = 1.0;
}

int main(int argc, char **argv)
{
    /* Retrieve problem size. */
    int n = N;
    int m = M;

    /* Variable declaration/allocation. */
    DATA_TYPE float_n;
    /* Device memory */
    DATA_TYPE(*data_d)
    [N];
    DATA_TYPE(*symmat_d)
    [M];
    DATA_TYPE *mean_d;
    DATA_TYPE *stddev_d;

    gpuErrchk(cudaMalloc(&data_d, n * m * sizeof(DATA_TYPE)));
    gpuErrchk(cudaMalloc(&symmat_d, m * m * sizeof(DATA_TYPE)));
    gpuErrchk(cudaMalloc(&mean_d, m * sizeof(DATA_TYPE)));
    gpuErrchk(cudaMalloc(&stddev_d, m * sizeof(DATA_TYPE)));

    /* Pinned host memory */
    DATA_TYPE(*data)
    [N];
    DATA_TYPE(*symmat)
    [M];

    gpuErrchk(cudaMallocHost(&data, n * m * sizeof(DATA_TYPE)));
    gpuErrchk(cudaMallocHost(&symmat, m * m * sizeof(DATA_TYPE)));

    DATA_TYPE(*data_host)
    [N];
    DATA_TYPE(*symmat_host)
    [M];
    DATA_TYPE *mean_host;
    DATA_TYPE *stddev_host;

    data_host = (DATA_TYPE(*)[N])
        malloc(n * m * sizeof(DATA_TYPE));

    symmat_host = (DATA_TYPE(*)[M])
        malloc(m * m * sizeof(DATA_TYPE));

    mean_host = (DATA_TYPE *)
        malloc(m * sizeof(DATA_TYPE));

    stddev_host = (DATA_TYPE *)
        malloc(m * sizeof(DATA_TYPE));

    if (!data_host || !symmat_host ||
        !mean_host || !stddev_host)
    {
        fprintf(stderr, "Host memory allocation failed\n");
        exit(EXIT_FAILURE);
    }
    /* Initialize array(s). */

    init_array(m, n, &float_n, data);
    init_array(m, n, &float_n, data_host);

    /* Measure GPU execution time. */
    // auto gpu_start = std::chrono::steady_clock::now();

    // kernel_correlation_gpu(m, n, float_n,data, symmat, mean, stddev);

    // auto gpu_end = std::chrono::steady_clock::now();

    auto gpu_start = std::chrono::steady_clock::now();

    /* Transfer input from pinned host memory to device memory. */
    gpuErrchk(cudaMemcpy(data_d, data,
                         n * m * sizeof(DATA_TYPE),
                         cudaMemcpyHostToDevice));

    /* Execute the four CUDA kernels. */
    kernel_correlation_gpu(m, n, float_n,
                           data_d, symmat_d, mean_d, stddev_d);

    /* Transfer results from device memory to pinned host memory. */
    gpuErrchk(cudaMemcpy(symmat, symmat_d,
                         m * m * sizeof(DATA_TYPE),
                         cudaMemcpyDeviceToHost));

    auto gpu_end = std::chrono::steady_clock::now();

    double gpu_time = std::chrono::duration<double>(gpu_end - gpu_start).count();

    /* Measure host execution time for comparison. */
    auto host_start = std::chrono::steady_clock::now();

    kernel_correlation_host(m, n, float_n, data_host, symmat_host, mean_host, stddev_host);

    auto host_end = std::chrono::steady_clock::now();

    double host_time = std::chrono::duration<double>(host_end - host_start).count();
    /* Calculate achieved GFLOPS. */
    double flops = (double)n * m * (m - 1);

    double gpu_gflops = flops / (gpu_time * 1e9);

    double host_gflops = flops / (host_time * 1e9);
    /* Report execution results. */
    printf("correlation (GPU):  %10.6f sec  %8.3f GFLOPS\n", gpu_time, gpu_gflops);

    printf("correlation (HOST): %10.6f sec  %8.3f GFLOPS\n", host_time, host_gflops);

    /* Validate GPU output against the host implementation. */
    double max_error = 0.0;
    double tolerance = 1e-5;
    bool valid = true;

    for (int i = 0; i < m; i++)
    {
        for (int j = 0; j < m; j++)
        {
            double error = fabs(
                (double)symmat[i][j] - symmat_host[i][j]);

            if (!isfinite(error))
            {
                valid = false;
                continue;
            }

            if (error > max_error)
                max_error = error;

            if (error > tolerance)
                valid = false;
        }
    }

    printf("Maximum error: %.10e\n", max_error);

    printf("Validation: %s\n", valid ? "PASSED" : "FAILED");

    /* Prevent dead-code elimination. All live-out data must be printed
       by the function call in argument. */
    polybench_prevent_dce(print_array(m, symmat));

    /* Free managed and host memory. */
    //
    /* Free device memory. */
    gpuErrchk(cudaFree(data_d));
    gpuErrchk(cudaFree(symmat_d));
    gpuErrchk(cudaFree(mean_d));
    gpuErrchk(cudaFree(stddev_d));

    /* Free pinned host memory. */
    gpuErrchk(cudaFreeHost(data));
    gpuErrchk(cudaFreeHost(symmat));

    free(data_host);
    free(symmat_host);
    free(mean_host);
    free(stddev_host);

    return 0;
}

/**
Kernel              	Grid type	     Work per thread       	Complexity:

Mean	             ==>  1D	         One column	            O(NM)
Standard deviation ==>	1D	         One column	            O(NM)
Normalization      ==>	2D	         One element	          O(NM)
Correlation	       ==>  2D	         One pair of columns	  O(NM²)

 */
