// Records phase space density f(x, v) of each beam as the OpenMP simulation runs, for scripts/view_3d.py.
// Particles are binned on the fly, so the file size depends on the bins and frames, not on the particle count.
//
//   ./build/ts_volume <A> <output file> [steps between frames = 5] [particles per cell = 51200] [x bins = 512] [v bins = 256]
//
// The file is a VolumeHeader, then one frame per saved step: t, kinetic and field energy as doubles, E on the
// grid as floats, then the counts of the +vb beam and the -vb beam as uint16 [v bins][x bins].
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <omp.h>
#include "threaded.hpp"

struct VolumeHeader
{
    char magic[8];
    int32_t particles, cells, frames, every, xbins, vbins;
    double L, dt, A, vmax;
};
static_assert(sizeof(VolumeHeader) == 64, "VolumeHeader must have no padding");

const double VMAX = 4.0;

static size_t saturated = 0, outside = 0;

static void writeFrame(FILE *f, int step, const Grid &g, const vector<Particle> &plasma, size_t total, int nx, int nv)
{
    Energy e = threadedMeasure(g, plasma, total);
    double head[3] = { step * DT, e.kinetic, e.field };
    fwrite(head, sizeof(double), 3, f);

    vector<float> E(g.retCells());
    for (int i = 0; i < g.retCells(); i++) E[i] = (float)g.retE(i);
    fwrite(E.data(), sizeof(float), E.size(), f);

    size_t bins = (size_t)nx * nv;
    vector<uint32_t> counts(2 * bins, 0);
    double sx = nx / g.retLength(), sv = nv / (2 * VMAX);
    size_t lost = 0;
    #pragma omp parallel reduction(+ : lost)
    {
        vector<uint32_t> mine(2 * bins, 0);
        #pragma omp for schedule(static) nowait
        for (size_t p = 0; p < plasma.size(); p++)
        {
            int ix = std::min((int)(plasma[p].retPos() * sx), nx - 1);
            int iv = (int)floor((plasma[p].retVel() + VMAX) * sv);
            if (iv < 0 || iv >= nv) { lost++; continue; }
            mine[(p & 1) * bins + (size_t)iv * nx + ix]++;
        }
        #pragma omp critical
        for (size_t b = 0; b < mine.size(); b++) counts[b] += mine[b];
    }
    outside += lost;

    vector<uint16_t> out(2 * bins);
    for (size_t b = 0; b < out.size(); b++)
    {
        if (counts[b] > UINT16_MAX) saturated++;
        out[b] = (uint16_t)std::min<uint32_t>(counts[b], UINT16_MAX);
    }
    fwrite(out.data(), sizeof(uint16_t), out.size(), f);
}

int main(int argc, char **argv)
{
    if (argc < 3)
    {
        cerr << "usage: " << argv[0] << " <A> <output file> [steps between frames = 5] [particles per cell = 51200] [x bins = 512] [v bins = 256]" << endl;
        return 1;
    }
    Setup s;
    s.A = atof(argv[1]);
    int every = argc > 3 ? atoi(argv[3]) : 5;
    s.perCell = argc > 4 ? atoi(argv[4]) : 51200;
    int nx = argc > 5 ? atoi(argv[5]) : 512;
    int nv = argc > 6 ? atoi(argv[6]) : 256;
    if (every < 1 || s.perCell < 1 || nx < 1 || nv < 1)
    {
        cerr << "every argument after the output file must be at least 1" << endl;
        return 1;
    }

    Grid g(PAPER_L, PAPER_N);
    size_t total = (size_t)s.perCell * g.retCells();
    vector<Particle> plasma = initParticles(g, s);
    int steps = (int)round(50.0 / DT);

    FILE *f = fopen(argv[2], "wb");
    if (!f)
    {
        cerr << "cannot write " << argv[2] << endl;
        return 1;
    }
    VolumeHeader h = {};
    memcpy(h.magic, "TSVOLUM", 8);
    h.particles = (int32_t)total;
    h.cells = g.retCells();
    h.frames = steps / every + 1;
    h.every = every;
    h.xbins = nx;
    h.vbins = nv;
    h.L = g.retLength();
    h.dt = DT;
    h.A = s.A;
    h.vmax = VMAX;
    fwrite(&h, sizeof(h), 1, f);

    cout << "A = " << s.A << ", " << total << " particles, " << omp_get_max_threads() << " threads, " << h.frames
         << " frames" << endl;
    double start = omp_get_wtime();
    threadedDepositCharge(g, plasma, total);
    g.addBackground();
    g.fieldSolve();
    writeFrame(f, 0, g, plasma, total, nx, nv);
    for (int step = 1; step <= steps; step++)
    {
        threadedPush(g, plasma);
        threadedDepositCharge(g, plasma, total);
        g.addBackground();
        g.fieldSolve();
        if (step % every == 0) writeFrame(f, step, g, plasma, total, nx, nv);
        if (step % 200 == 0)
            cout << "step " << step << " of " << steps << ", " << (int)(omp_get_wtime() - start) << " s" << endl;
    }

    if (fclose(f) != 0)
    {
        cerr << "could not finish writing " << argv[2] << endl;
        return 1;
    }
    cout << argv[2] << ": " << saturated << " saturated bins, " << outside << " particle samples outside |v| < " << VMAX
         << endl;
}
