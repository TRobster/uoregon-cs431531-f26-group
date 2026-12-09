#include "run.hpp"
#include "snapshot.hpp"
#include "gpu.hpp"
#include <cuda_runtime.h>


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
    cout << "gpu " << gpu.name << "\n" << endl;

    // "gpu" and 1 (one GPU) label this version's rows in output/timing.csv. gpu.cu picks each kernel's block
    // count itself and copies the particles to the GPU on first use.
    Version v = { gpuPush, deposit, gpuMeasure, nullptr, 0, 1, "gpu", 1 };
    return snapshotCommand(v, argc, argv);
}
