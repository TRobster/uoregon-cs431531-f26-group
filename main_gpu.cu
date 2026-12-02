#include "run.hpp"
#include "snapshot.hpp"
#include <cuda_runtime.h>

struct DevParticle
{
    double x;
    double v;
};
static_assert(sizeof(DevParticle) == sizeof(Particle), "Particle layout must stay x then v");

#define CHECK(call)                                                                          \
    do                                                                                       \
    {                                                                                        \
        cudaError_t status = (call);                                                         \
        if (status != cudaSuccess)                                                           \
        {                                                                                    \
            fprintf(stderr, "cuda error: %s at %s:%d\n", cudaGetErrorString(status), __FILE__, __LINE__); \
            exit(1);                                                                         \
        }                                                                                    \
    } while (0)

const int BLOCK = 256;
static int maxBlocks = 1024;

static DevParticle *dParticles = nullptr;
static double *dE = nullptr;
static double *dRho = nullptr;
static double *dPartial = nullptr;
static size_t dCount = 0;
static int dBlocks = 0;

__device__ double wrapPos(double x, double L)
{
    x = fmod(x, L);
    if (x < 0.0) x += L;
    if (x >= L) x = 0.0;
    return x;
}

__device__ int cellOf(double x, double h)
{
    int i = (int)floor(x / h);
    return i >= PAPER_N ? PAPER_N - 1 : i;
}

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

    for (int i = threadIdx.x; i < PAPER_N; i += blockDim.x) atomicAdd(&rho[i], local[i]);
}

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

static void release()
{
    cudaFree(dParticles);
    cudaFree(dE);
    cudaFree(dRho);
    cudaFree(dPartial);
}

// moves the particles to the device, where they stay for the whole run
void gpuAttach(const Grid &g, vector<Particle> &plasma)
{
    if (g.retCells() != PAPER_N)
    {
        fprintf(stderr, "the kernels are written for %d cells\n", PAPER_N);
        exit(1);
    }
    release();
    dCount = plasma.size();
    dBlocks = (int)min((size_t)maxBlocks, (dCount + BLOCK - 1) / BLOCK);
    CHECK(cudaMalloc(&dParticles, dCount * sizeof(DevParticle)));
    CHECK(cudaMalloc(&dE, PAPER_N * sizeof(double)));
    CHECK(cudaMalloc(&dRho, PAPER_N * sizeof(double)));
    CHECK(cudaMalloc(&dPartial, 2 * dBlocks * sizeof(double)));
    CHECK(cudaMemcpy(dParticles, plasma.data(), dCount * sizeof(DevParticle), cudaMemcpyHostToDevice));
}

void gpuPush(const Grid &g, vector<Particle> &)
{
    CHECK(cudaMemcpy(dE, g.EData(), PAPER_N * sizeof(double), cudaMemcpyHostToDevice));
    pushKernel<<<dBlocks, BLOCK>>>(dParticles, dCount, dE, g.retLength(), g.retSpacing(), ELECTRON_Q / ELECTRON_M, DT);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
}

void gpuDeposit(Grid &g, const vector<Particle> &, size_t total)
{
    CHECK(cudaMemset(dRho, 0, PAPER_N * sizeof(double)));
    depositKernel<<<dBlocks, BLOCK>>>(dParticles, dCount, dRho, g.chargeWeight(total), g.retSpacing());
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(g.rhoData(), dRho, PAPER_N * sizeof(double), cudaMemcpyDeviceToHost));
    g.addBackground();
}

Energy gpuMeasure(const Grid &g, const vector<Particle> &, size_t total)
{
    measureKernel<<<dBlocks, BLOCK>>>(dParticles, dCount, dPartial);
    CHECK(cudaGetLastError());
    vector<double> partial(2 * dBlocks);
    CHECK(cudaMemcpy(partial.data(), dPartial, partial.size() * sizeof(double), cudaMemcpyDeviceToHost));

    double ke = 0.0, mom = 0.0;
    for (int b = 0; b < dBlocks; b++)
    {
        ke += partial[2 * b];
        mom += partial[2 * b + 1];
    }
    double m = macroMass(g, total);
    return { 0.5 * m * ke, g.fieldEnergy(), m * mom };
}

vector<Particle> gpuGather(const vector<Particle> &, size_t)
{
    vector<Particle> all(dCount);
    CHECK(cudaMemcpy(all.data(), dParticles, dCount * sizeof(DevParticle), cudaMemcpyDeviceToHost));
    return all;
}

int main(int argc, char **argv)
{
    int devices = 0;
    cudaGetDeviceCount(&devices);
    if (devices == 0)
    {
        fprintf(stderr, "no cuda device\n");
        return 1;
    }
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    const char *blocksText = getenv("GPU_BLOCKS");
    if (blocksText)
    {
        maxBlocks = atoi(blocksText);
        if (maxBlocks < 1 || maxBlocks > 65535)
        {
            fprintf(stderr, "GPU_BLOCKS must be a whole number from 1 to 65535\n");
            return 1;
        }
    }
    cout << "gpu " << prop.name << ", at most " << maxBlocks << " thread blocks of " << BLOCK << " threads\n" << endl;

    Version v = { gpuPush, gpuDeposit, gpuMeasure, gpuGather, 0, 1, "gpu", maxBlocks, gpuAttach };
    if (argc > 1) return snapshotCommand(v, argc, argv);
    runPaper(v);
}
