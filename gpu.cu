#include "gpu.hpp"
#include <cuda_runtime.h>
#include <stdexcept>


/*
Authors: Hayden Rivas, Trevor Robbins, Greg Morrison
Class: CS431
Professor: Choi
Project: GPU Port of Code
*/
// GPU version of threaded.cpp, with one kernel each for push, deposit and measure. These are the kernels that
// produced the GPU timings and Nsight Compute numbers in results/dataset-20261202-124327 (main_gpu.cu at
// commit 9754935). The particles stay on the GPU and the field solve stays on the CPU, so each step only
// copies E to the GPU, and rho and the energy sums back.
//
// Every kernel runs the same number of blocks of BLOCK threads: one block per BLOCK particles, but at most
// maxBlocks (GPU_BLOCKS, see main_gpu.cu). Each thread then takes every (blocks x BLOCK)-th particle, a
// grid-stride loop, so any block count covers all the particles.

const int BLOCK = GPU_BLOCK;
static int maxBlocks = GPU_DEFAULT_BLOCKS;

// a particle on the GPU, the same 16 bytes as Particle: the position, then the velocity
struct DevParticle
{
    double x;
    double v;
};
static_assert(sizeof(DevParticle) == sizeof(Particle), "Particle layout must stay x then v");

// GPU memory
static DevParticle *dParticles = nullptr;
static double *dE = nullptr;
static double *dRho = nullptr;
static double *dPartial = nullptr;      // measure's sums, two per block
static size_t dCount = 0;               // particles on the GPU
static int dBlocks = 0;                 // blocks every kernel runs, set by upload

// same as Particle::cellIndex, which only exists on the CPU
__device__ int cellOf(double x, double h)
{
    int i = (int)floor(x / h);
    return i >= PAPER_N ? PAPER_N - 1 : i;
}

// same as Grid::wrap, eq. (10)
__device__ double wrapPos(double x, double L)
{
    x = fmod(x, L);
    if (x < 0.0) x += L;
    if (x >= L) x = 0.0;
    return x;
}

// eqs. (7) to (10), each thread pushes every (blocks x BLOCK)-th particle
__global__ void pushKernel(DevParticle *p, size_t count, const double *E, double L, double h, double qm, double dt)
{
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < count; i += (size_t)gridDim.x * blockDim.x)
    {
        double x = p[i].x;
        double v = p[i].v;
        int c = cellOf(x, h);
        double f = (x - c * h) / h;
        double e = E[c] + f * (E[(c + 1) % PAPER_N] - E[c]);
        v += qm * e * dt;
        p[i].x = wrapPos(x + v * dt, L);
        p[i].v = v;
    }
}

// Same as Grid::scatter, but each block keeps its own copy of rho in shared memory, the fast memory inside
// each SM. The block's threads add their particles' charge into that copy with shared-memory atomic adds,
// then the block adds its whole copy into rho in GPU memory once. So the two atomic adds per particle stay
// inside the SMs, and only blocks * PAPER_N atomic adds reach rho.
__global__ void depositKernel(const DevParticle *p, size_t count, double *rho, double w, double h)
{
    __shared__ double local[PAPER_N];
    for (int i = threadIdx.x; i < PAPER_N; i += blockDim.x) local[i] = 0.0;
    __syncthreads();

    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < count; i += (size_t)gridDim.x * blockDim.x)
    {
        double x = p[i].x;
        int c = cellOf(x, h);
        double f = (x - c * h) / h;
        atomicAdd(&local[c], w * (1.0 - f));
        atomicAdd(&local[(c + 1) % PAPER_N], w * f);
    }
    __syncthreads();

    // once every thread of the block is done, add the block's copy into rho, one cell per thread
    for (int i = threadIdx.x; i < PAPER_N; i += blockDim.x) atomicAdd(&rho[i], local[i]);
}

// Like the OpenMP reduction. Each thread adds up its own share, then the block adds its threads' sums in
// shared memory as a tree, halving the active threads each round, and thread 0 writes the block's two sums.
// The CPU adds the blocks' sums together.
__global__ void measureKernel(const DevParticle *p, size_t count, double *partial)
{
    __shared__ double sumSq[BLOCK];
    __shared__ double sum[BLOCK];
    double sq = 0.0, s = 0.0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < count; i += (size_t)gridDim.x * blockDim.x)
    {
        double v = p[i].v;
        sq += v * v;
        s += v;
    }
    sumSq[threadIdx.x] = sq;
    sum[threadIdx.x] = s;
    __syncthreads();

    for (int half = BLOCK / 2; half > 0; half >>= 1)
    {
        if (threadIdx.x < half)
        {
            sumSq[threadIdx.x] += sumSq[threadIdx.x + half];
            sum[threadIdx.x] += sum[threadIdx.x + half];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0)
    {
        partial[2 * blockIdx.x] = sumSq[0];
        partial[2 * blockIdx.x + 1] = sum[0];
    }
}

static void check(cudaError_t error)
{
    if (error != cudaSuccess) throw runtime_error(string("CUDA, ") + cudaGetErrorString(error));
}

void gpuSetMaxBlocks(int blocks)
{
    maxBlocks = blocks;
}

// Copies the particles to the GPU the first time, which is before the timed loop. After that only the GPU
// copy moves and plasma keeps the starting values, so this supports one set of particles per run.
static void upload(const Grid &g, const vector<Particle> &plasma)
{
    if (dParticles) return;
    if (g.retCells() != PAPER_N) throw runtime_error("the kernels are written for " + to_string(PAPER_N) + " cells");

    dCount = plasma.size();
    dBlocks = (int)min((size_t)maxBlocks, (dCount + BLOCK - 1) / BLOCK);
    check(cudaMalloc(&dParticles, dCount * sizeof(DevParticle)));
    check(cudaMalloc(&dE, PAPER_N * sizeof(double)));
    check(cudaMalloc(&dRho, PAPER_N * sizeof(double)));
    check(cudaMalloc(&dPartial, 2 * dBlocks * sizeof(double)));
    check(cudaMemcpy(dParticles, plasma.data(), dCount * sizeof(DevParticle), cudaMemcpyHostToDevice));
}

// kernels run in the background, so push waits for its kernel or its time would count towards deposit.
// Deposit and measure need no wait: their copy back to the CPU waits for the kernel to finish.
void gpuPush(const Grid &g, vector<Particle> &plasma)
{
    upload(g, plasma);
    check(cudaMemcpy(dE, g.EData(), PAPER_N * sizeof(double), cudaMemcpyHostToDevice));
    pushKernel<<<dBlocks, BLOCK>>>(dParticles, dCount, dE, g.retLength(), g.retSpacing(), ELECTRON_Q / ELECTRON_M, DT);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
}

void gpuDepositCharge(Grid &g, const vector<Particle> &plasma, size_t total)
{
    upload(g, plasma);
    check(cudaMemset(dRho, 0, PAPER_N * sizeof(double)));
    depositKernel<<<dBlocks, BLOCK>>>(dParticles, dCount, dRho, g.chargeWeight(total), g.retSpacing());
    check(cudaGetLastError());
    check(cudaMemcpy(g.rhoData(), dRho, PAPER_N * sizeof(double), cudaMemcpyDeviceToHost));
}

Energy gpuMeasure(const Grid &g, const vector<Particle> &plasma, size_t total)
{
    upload(g, plasma);
    measureKernel<<<dBlocks, BLOCK>>>(dParticles, dCount, dPartial);
    check(cudaGetLastError());
    vector<double> partial(2 * dBlocks);
    check(cudaMemcpy(partial.data(), dPartial, partial.size() * sizeof(double), cudaMemcpyDeviceToHost));

    double ke = 0.0, mom = 0.0;
    for (int b = 0; b < dBlocks; b++)
    {
        ke += partial[2 * b];
        mom += partial[2 * b + 1];
    }
    double m = macroMass(g, total);
    return { 0.5 * m * ke, g.fieldEnergy(), m * mom };
}
