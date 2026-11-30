#pragma once
#include "sim.hpp"

void threadedPush(const Grid &g, vector<Particle> &plasma);

void threadedDepositCharge(Grid &g, const vector<Particle> &plasma, size_t total);

Energy threadedMeasure(const Grid &g, const vector<Particle> &plasma, size_t total);
