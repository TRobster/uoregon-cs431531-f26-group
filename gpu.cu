#include "gpu.hpp"
#include <cuda_runtime.h>
#include <stdexcept>


/*
Authors: Hayden Rivas, Trevor Robbins, Greg Morrison
Class: CS431 
Professor: Choi
Project: GPU Port of Code 
*/
// Basic GPU version of threaded.cpp, with one kernel each for push, deposit and measure.
// The particles stay on the GPU and the field solve stays on the CPU, so each step only copies
// E to the GPU, and rho and the energy sums back.

const int BLOCK = 256;                  
const int DEPOSIT_BLOCK = 512;          
const int SUM_BLOCKS = 256;             
const int SUMS = SUM_BLOCKS * BLOCK;    // partial sums in measure, one per thread

// on the GPU a particle is a double2, x is the position and y is the velocity
static_assert(sizeof(Particle) == sizeof(double2), "Particle must be exactly two doubles");

// GPU memory
static double2 *dParticles = nullptr;
static double *dE = nullptr;
static double *dRho = nullptr;
static double2 *dSums = nullptr;
static int depositBlocks = 0;           // blocks that fit on the GPU at once, set by upload

// same as Particle::cellIndex, which only exists on the CPU, local device return value for same fucntion
__device__ int cellIndex(double x, double h, int n)
{
    int i = floor(x / h);
    if (i >= n) i = n - 1;
    return i;
}

// same as Grid::wrap, eq. (10)
__device__ double wrap(double x, double L)
{
    x = fmod(x, L);
    if (x < 0.0) x += L;
    if (x >= L) x = 0.0;
    return x;
}

// eqs. (7) to (10), one thread per particle
__global__ void pushKernel(double2 *particles, int count, const double *E, double L, double h, int n)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= count) return;

    double x = particles[p].x;
    double v = particles[p].y;

    int i = cellIndex(x, h, n);
    double f = (x - i * h) / h;
    double Ep = E[i] + f * (E[(i + 1) % n] - E[i]);

    v += ELECTRON_Q / ELECTRON_M * Ep * DT;
    x = wrap(x + v * DT, L);
    particles[p] = make_double2(x, v);
}

// Same as Grid::scatter, but each block keeps its own copy of rho in shared memory, the fast memory inside
// each SM. The block's threads add their particles' charge into that copy with shared-memory atomic adds,
// then the block adds its whole copy into rho in GPU memory once. So the two atomic adds per particle stay
// inside the SMs, and only blocks * n atomic adds reach rho.
__global__ void depositKernel(const double2 *particles, int count, double *rho, double w, double h, int n)
{
    // this block's copy of rho, n doubles, sized by the launch, starts at zero
    extern __shared__ double blockRho[];
    for (int c = threadIdx.x; c < n; c += blockDim.x) blockRho[c] = 0.0;
    __syncthreads();

    // a fixed number of blocks, so each thread takes every threads-th particle
    int threads = gridDim.x * blockDim.x;
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < count; p += threads)
    {
        double x = particles[p].x;
        int i = cellIndex(x, h, n);
        double f = (x - i * h) / h;

        atomicAdd(&blockRho[i], w * (1.0 - f));
        atomicAdd(&blockRho[(i + 1) % n], w * f);
    }
    __syncthreads();

    // once every thread of the block is done, add the block's copy into rho, one cell per thread
    for (int c = threadIdx.x; c < n; c += blockDim.x) atomicAdd(&rho[c], blockRho[c]);
}

// like the OpenMP reduction, each thread adds up its own share and the CPU adds the partial sums together
__global__ void measureKernel(const double2 *particles, int count, double2 *sums)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int threads = gridDim.x * blockDim.x;

    double ke = 0.0, mom = 0.0;
    for (int p = t; p < count; p += threads)
    {
        double v = particles[p].y;
        ke += v * v;
        mom += v;
    }
    sums[t] = make_double2(ke, mom);
}

static void check(cudaError_t error)
{
    if (error != cudaSuccess) throw runtime_error(string("CUDA, ") + cudaGetErrorString(error));
}

// kernels run in the background, so wait for them to finish or their time would count towards the next part
static void finishKernel()
{
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
}

// enough blocks for one thread per particle
static int blocksFor(int count, int threads = BLOCK)
{
    return (count + threads - 1) / threads;
}

// Copies the particles to the GPU the first time, which is before the timed loop. After that only the GPU
// copy moves and plasma keeps the starting values, so this supports one set of particles per run.
static void upload(const Grid &g, const vector<Particle> &plasma)
{
    if (dParticles) return;
    size_t bytes = plasma.size() * sizeof(double2);
    check(cudaMalloc(&dParticles, bytes));
    check(cudaMalloc(&dE, g.retCells() * sizeof(double)));
    check(cudaMalloc(&dRho, g.retCells() * sizeof(double)));
    check(cudaMalloc(&dSums, SUMS * sizeof(double2)));
    check(cudaMemcpy(dParticles, plasma.data(), bytes, cudaMemcpyHostToDevice));

    // Deposit uses just enough blocks to fill every SM once. More blocks would only add more copies of rho
    // to merge, and fewer would leave SMs idle.
    int device, sms, perSM;
    check(cudaGetDevice(&device));
    check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSM, depositKernel, DEPOSIT_BLOCK, g.retCells() * sizeof(double)));
    depositBlocks = sms * perSM;
}

void gpuPush(const Grid &g, vector<Particle> &plasma)
{
    int n = g.retCells();
    int count = (int)plasma.size();

    upload(g, plasma);
    check(cudaMemcpy(dE, g.EData(), n * sizeof(double), cudaMemcpyHostToDevice));
    pushKernel<<<blocksFor(count), BLOCK>>>(dParticles, count, dE, g.retLength(), g.retSpacing(), n);
    finishKernel();
}

void gpuDepositCharge(Grid &g, const vector<Particle> &plasma, size_t total)
{
    int n = g.retCells();
    int count = (int)plasma.size();
    double w = g.chargeWeight(total);

    upload(g, plasma);
    check(cudaMemset(dRho, 0, n * sizeof(double)));
    int blocks = min(depositBlocks, blocksFor(count, DEPOSIT_BLOCK));
    depositKernel<<<blocks, DEPOSIT_BLOCK, n * sizeof(double)>>>(dParticles, count, dRho, w, g.retSpacing(), n);
    finishKernel();
    check(cudaMemcpy(g.rhoData(), dRho, n * sizeof(double), cudaMemcpyDeviceToHost));
}

Energy gpuMeasure(const Grid &g, const vector<Particle> &plasma, size_t total)
{
    int count = (int)plasma.size();
    double m = macroMass(g, total);
    double ke = 0.0, mom = 0.0;

    upload(g, plasma);
    measureKernel<<<SUM_BLOCKS, BLOCK>>>(dParticles, count, dSums);
    finishKernel();

    vector<double2> sums(SUMS);
    check(cudaMemcpy(sums.data(), dSums, SUMS * sizeof(double2), cudaMemcpyDeviceToHost));
    for (int t = 0; t < SUMS; t++)
    {
        ke += sums[t].x;
        mom += sums[t].y;
    }
    return { 0.5 * m * ke, g.fieldEnergy(), m * mom };
}
