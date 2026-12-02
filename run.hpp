#pragma once
#include "sim.hpp"

struct Version
{
    void (*push)(const Grid &g, vector<Particle> &plasma);
    void (*deposit)(Grid &g, const vector<Particle> &plasma, size_t total);
    Energy (*measure)(const Grid &g, const vector<Particle> &plasma, size_t total);
    vector<Particle> (*gather)(const vector<Particle> &plasma, size_t total);
    int rank;
    int ranks;
    const char *name;
    int threads;
    void (*attach)(const Grid &g, vector<Particle> &plasma);
};

size_t sliceStart(size_t total, int rank, int ranks);

void runPaper(const Version &v);
