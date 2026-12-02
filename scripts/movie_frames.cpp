// Records the serial simulation as it runs, for scripts/plot_movie.py. It takes the same steps as ts_serial
// with no arguments (run.cpp), so its frames at t = 25 and t = 50 match phase_A*_t25.csv and phase_A*_t50.csv.
//
//   g++ -O2 -std=c++17 -D_USE_MATH_DEFINES -I. scripts/movie_frames.cpp particle.cpp sim.cpp -o build/movie_frames
//   ./build/movie_frames <A> <output file> [steps between frames = 10] [particles per cell = 100]
//
// The file is a MovieHeader, then one frame per saved step: t, kinetic and field energy as doubles, then E on
// the grid, every x and every v as floats. Floats keep the file small and are still far finer than a pixel.
#include "sim.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>

struct MovieHeader
{
    char magic[8];
    int32_t particles, cells, frames, every;
    double L, dt, A;
};
static_assert(sizeof(MovieHeader) == 48, "MovieHeader must have no padding");

static void writeFrame(FILE *f, int step, const Grid &g, const vector<Particle> &plasma, size_t total)
{
    Energy e = measure(g, plasma, total);
    double head[3] = { step * DT, e.kinetic, e.field };
    fwrite(head, sizeof(double), 3, f);

    vector<float> E(g.retCells());
    for (int i = 0; i < g.retCells(); i++) E[i] = (float)g.retE(i);
    fwrite(E.data(), sizeof(float), E.size(), f);

    vector<float> x(plasma.size()), v(plasma.size());
    for (size_t p = 0; p < plasma.size(); p++)
    {
        x[p] = (float)plasma[p].retPos();
        v[p] = (float)plasma[p].retVel();
    }
    fwrite(x.data(), sizeof(float), x.size(), f);
    fwrite(v.data(), sizeof(float), v.size(), f);
}

int main(int argc, char **argv)
{
    if (argc < 3)
    {
        cerr << "usage: " << argv[0] << " <A> <output file> [steps between frames = 10] [particles per cell = 100]" << endl;
        return 1;
    }
    Setup s;
    s.A = atof(argv[1]);
    int every = argc > 3 ? atoi(argv[3]) : 10;
    if (argc > 4) s.perCell = atoi(argv[4]);
    if (every < 1 || s.perCell < 1)
    {
        cerr << "steps between frames and particles per cell must be at least 1" << endl;
        return 1;
    }

    Grid g(PAPER_L, PAPER_N);
    size_t total = (size_t)s.perCell * g.retCells();
    vector<Particle> plasma = initParticles(g, s);
    int steps = (int)round(50.0 / DT);   // T_END in run.cpp

    FILE *f = fopen(argv[2], "wb");
    if (!f)
    {
        cerr << "cannot write " << argv[2] << endl;
        return 1;
    }
    MovieHeader h = {};
    memcpy(h.magic, "TSMOVIE", 8);
    h.particles = (int32_t)total;
    h.cells = g.retCells();
    h.frames = steps / every + 1;
    h.every = every;
    h.L = g.retLength();
    h.dt = DT;
    h.A = s.A;
    fwrite(&h, sizeof(h), 1, f);

    // the same order as run.cpp and main_serial.cpp: deposit and solve once, then push, deposit, solve each step
    g.depositCharge(plasma, total);
    g.addBackground();
    g.fieldSolve();
    writeFrame(f, 0, g, plasma, total);
    for (int step = 1; step <= steps; step++)
    {
        for (size_t p = 0; p < plasma.size(); p++) pushParticle(g, plasma[p]);
        g.depositCharge(plasma, total);
        g.addBackground();
        g.fieldSolve();
        if (step % every == 0) writeFrame(f, step, g, plasma, total);
    }

    if (fclose(f) != 0)
    {
        cerr << "could not finish writing " << argv[2] << endl;
        return 1;
    }
    cout << argv[2] << ": A = " << s.A << ", " << total << " particles, " << h.frames << " frames, one every "
         << every << " steps" << endl;
}
