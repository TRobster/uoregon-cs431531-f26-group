#pragma once
#include "sim.hpp"

const int GPU_BLOCK = 256;              // threads per block, in every kernel
const int GPU_DEFAULT_BLOCKS = 1024;    // most blocks per kernel when GPU_BLOCKS is not set

// the most blocks each kernel may run, call it before the first kernel
void gpuSetMaxBlocks(int blocks);

void gpuPush(const Grid &g, vector<Particle> &plasma);

void gpuDepositCharge(Grid &g, const vector<Particle> &plasma, size_t total);

Energy gpuMeasure(const Grid &g, const vector<Particle> &plasma, size_t total);
