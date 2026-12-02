#pragma once
#include "sim.hpp"

void gpuPush(const Grid &g, vector<Particle> &plasma);

void gpuDepositCharge(Grid &g, const vector<Particle> &plasma, size_t total);

Energy gpuMeasure(const Grid &g, const vector<Particle> &plasma, size_t total);
