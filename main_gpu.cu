#include "run.hpp"
#include "snapshot.hpp"
#include "gpu.hpp"
#include <cuda_runtime.h>
#include <cstdlib>


/*
Authors: Hayden Rivas, Trevor Robbins, Greg Morrison
Class: CS431 
Professor: Choi
Project: GPU Launch-Port of Code 
*/

void deposit(Grid &g, const vector<Particle> &plasma, size_t total)
{
    gpuDepositCharge(g, plasma, total);
    g.addBackground();
}

int main(int argc, char **argv)
{
    // the updated particles are only on the GPU, so anything that writes them to a file is not supported yet
    if (argc < 2 || string(argv[1]) != "time")
    {
        cerr << "usage: " << argv[0] << " time <A> <perCell> <t> [steps]" << endl;
        return 1;
    }

    cudaDeviceProp gpu;
    cudaError_t error = cudaGetDeviceProperties(&gpu, 0);
    if (error != cudaSuccess)
    {
        cerr << "cannot use a GPU: " << cudaGetErrorString(error) << endl;
        return 1;
    }
    // GPU_BLOCKS is the most thread blocks each kernel runs, scripts/sweep.sh sets it for the block sweep
    int maxBlocks = GPU_DEFAULT_BLOCKS;
    const char *blocksText = getenv("GPU_BLOCKS");
    if (blocksText)
    {
        double blocks = readNumber(blocksText);
        if (!(blocks >= 1.0 && blocks <= 65535.0 && blocks == floor(blocks)))
        {
            cerr << "GPU_BLOCKS must be a whole number from 1 to 65535" << endl;
            return 1;
        }
        maxBlocks = (int)blocks;
    }
    gpuSetMaxBlocks(maxBlocks);
    cout << "gpu " << gpu.name << ", at most " << maxBlocks << " thread blocks of " << GPU_BLOCK << " threads\n" << endl;

    // the block limit goes in the threads column of output/timing.csv, which the GPU plots read as blocks.
    // gpu.cu copies the particles to the GPU on first use.
    Version v = { gpuPush, deposit, gpuMeasure, nullptr, 0, 1, "gpu", maxBlocks };
    return snapshotCommand(v, argc, argv);
}
