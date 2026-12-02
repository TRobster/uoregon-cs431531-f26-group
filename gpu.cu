#include "gpu.hpp"
#include <cuda_runtime.h>
#include <stdexcept>

// Basic GPU version of threaded.cpp, with one kernel each for push, deposit and measure.
// The particles stay on the GPU and the field solve stays on the CPU, so each step only copies
// E to the GPU, and rho and the energy sums back.

const int BLOCK = 256;                  // threads per block
const int SUM_BLOCKS = 256;             // blocks used by measure
const int SUMS = SUM_BLOCKS * BLOCK;    // partial sums in measure, one per thread

// on the GPU a particle is a double2, x is the position and y is the velocity
static_assert(sizeof(Particle) == sizeof(double2), "Particle must be exactly two doubles");

// GPU memory
static double2 *dParticles = nullptr;
static double *dE = nullptr;
static double *dRho = nullptr;
static double2 *dSums = nullptr;
static int depositBlocks = 0;           // blocks that fit on the GPU at once, set by upload

// same as Particle::cellIndex, which only exists on the CPU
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

// Shared-memory deposit without warp aggregation (commit eefab4f), kept for reference. 26M particles on an
// A100: deposit 0.449 ms/step at t = 25 but 0.795 ms/step at t = 0, where all 32 threads of a warp add to
// the same cell and the shared-memory atomic adds take turns. To time it again, uncomment it and launch it
// instead of depositKernel in gpuDepositCharge and in the occupancy call in upload.
/*
__global__ void depositSharedKernel(const double2 *particles, int count, double *rho, double w, double h, int n)
{
    extern __shared__ double blockRho[];    // n doubles, sized by the launch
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

    for (int c = threadIdx.x; c < n; c += blockDim.x) atomicAdd(&rho[c], blockRho[c]);
}
*/

// Same as Grid::scatter. Adding every particle straight into rho made all 52 million atomic adds per step
// queue in the L2 cache slices that hold rho's 4 KB. Instead, each block adds its particles into its own
// copy of rho in shared memory, then adds that copy to rho once, so only blocks * n adds reach the L2.
//
// A double atomicAdd to shared memory is a retry loop on the A100, so threads adding to the same cell take
// turns. While the particles are still sorted (t = 0), all 32 threads of a warp are in the same cell. So the
// threads of a warp that share a cell first add their charge together with shuffles, and only the lowest of
// them does the atomic adds.
__global__ void depositKernel(const double2 *particles, int count, double *rho, double w, double h, int n)
{
    const unsigned ALL = 0xffffffff;        // every thread of the warp
    extern __shared__ double blockRho[];    // n doubles, sized by the launch
    for (int c = threadIdx.x; c < n; c += blockDim.x) blockRho[c] = 0.0;
    __syncthreads();

    // A fixed number of blocks, so each thread takes every threads-th particle. The shuffles need all 32
    // threads, so the loop goes by the warp's first particle and the whole warp goes round it together.
    int lane = threadIdx.x % 32;
    int threads = gridDim.x * blockDim.x;
    for (int first = blockIdx.x * blockDim.x + threadIdx.x - lane; first < count; first += threads)
    {
        int p = first + lane;
        int i = -1;                         // past the last particle: no cell and no charge
        double left = 0.0, right = 0.0;     // charge for cells i and i + 1
        if (p < count)
        {
            double x = particles[p].x;
            i = cellIndex(x, h, n);
            double f = (x - i * h) / h;
            left = w * (1.0 - f);
            right = w * f;
        }

        // Peers are the threads with the same cell. Each round, every thread adds the sums of its next peer
        // above, and the peers whose sums were taken drop out, so after log2(peers) rounds the lowest peer
        // holds the total. If every thread is in a different cell, there are no rounds.
        unsigned peers = __match_any_sync(ALL, i);
        int rank = __popc(peers & ((1u << lane) - 1));   // peers below this thread
        bool lowest = rank == 0;
        peers &= ~((2u << lane) - 1);                     // keep only the peers above
        while (__any_sync(ALL, peers))
        {
            int next = __ffs(peers);                      // next peer above plus 1, 0 if none
            double l = __shfl_sync(ALL, left, next - 1);
            double r = __shfl_sync(ALL, right, next - 1);
            if (next)
            {
                left += l;
                right += r;
            }
            peers &= ~__ballot_sync(ALL, rank & 1);
            rank >>= 1;
        }

        if (lowest && i >= 0)
        {
            atomicAdd(&blockRho[i], left);
            atomicAdd(&blockRho[(i + 1) % n], right);
        }
    }
    __syncthreads();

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
static int blocksFor(int count)
{
    return (count + BLOCK - 1) / BLOCK;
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
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSM, depositKernel, BLOCK, g.retCells() * sizeof(double)));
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
    int blocks = min(depositBlocks, blocksFor(count));
    depositKernel<<<blocks, BLOCK, n * sizeof(double)>>>(dParticles, count, dRho, w, g.retSpacing(), n);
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
