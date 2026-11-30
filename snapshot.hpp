#pragma once
#include "run.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <stdint.h>
#include <string.h>
#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#endif

// Checkpoints, so a code change can be timed without repeating the setup or the run up to t=25.
//
//   save <A> <perCell>               writes the t=0 and t=25 checkpoints into snap/ (serial or omp)
//   time <A> <perCell> <t> [steps]   loads one and times only the simulation loop (any version)
//
// Run from the project root, for example:
//   ./build/ts_serial save 0.5 6400
//   ./build/ts_omp time 0.5 6400 25 100
//
// A file such as snap/state_A0.5_pc6400_t25.bin is a direct copy of the simulation's memory. Every value
// is the same 64 bit double the program computes with, so nothing is rounded. The order in the file is:
//   SnapHeader, rho[cells], phi[cells], E[cells], Particle[total]

// change the number after changing this layout, the setup or the physics, so old files are refused
const char SNAP_MAGIC[8] = "TSSNAP1";
const char *const SNAP_DIR = "snap";
const int SNAP_STEP = (int)round(25.0 / DT); // the t=25 checkpoint
const int SNAP_MAX_PER_CELL = 51200;         // 26,214,400 particles, 419 MB per file

struct SnapHeader
{
    char magic[8];
    uint64_t total;         // particle count over all ranks
    double L, dt;           // Table 1
    double A, vb, vth;      // Setup
    Energy energy;          // at this step
    double startEnergy;     // total energy at t=0
    double worstDrift;      // worst relative energy drift since t=0
    int32_t cells, perCell, mode, step;
    uint32_t seed, particleBytes;
};
static_assert(sizeof(SnapHeader) == 120, "SnapHeader must not have padding");
static_assert(is_trivially_copyable<SnapHeader>::value, "SnapHeader must stay trivially copyable");

inline string snapName(const Setup &s, int step)
{
    ostringstream name;
    name << SNAP_DIR << "/state_A" << fixed << setprecision(1) << s.A << "_pc" << s.perCell
         << "_t" << setprecision(0) << step * DT << ".bin";
    return name.str();
}

// the settings a file must have to be used by this build
inline SnapHeader snapHeader(const Grid &g, const Setup &s, int step)
{
    SnapHeader h = {};
    memcpy(h.magic, SNAP_MAGIC, sizeof(h.magic));
    h.total = (uint64_t)s.perCell * g.retCells();
    h.L = g.retLength();
    h.dt = DT;
    h.A = s.A;
    h.vb = s.vb;
    h.vth = s.vth;
    h.cells = g.retCells();
    h.perCell = s.perCell;
    h.mode = s.mode;
    h.step = step;
    h.seed = s.seed;
    h.particleBytes = sizeof(Particle);
    return h;
}

template <class T>
void sameSetting(const string &name, const char *what, T saved, T current)
{
    if (saved == current) return;
    ostringstream s;
    s << setprecision(17) << name << " was saved with " << what << " = " << saved << ", this run needs " << current;
    throw runtime_error(s.str());
}

// the limit is far above rounding error and far below a wrong answer, NaN also fails
inline void closeTo(const char *what, double value, double saved)
{
    if (fabs(value - saved) <= 1e-8 * max(1.0, fabs(saved))) return;
    throw runtime_error(string(what) + " does not match the checkpoint, the file is damaged or the code is wrong");
}

inline void saveState(const string &name, const SnapHeader &h, const Grid &g, const vector<Particle> &plasma)
{
    int n = g.retCells();
    vector<double> fields(3 * n);
    for (int i = 0; i < n; i++)
    {
        fields[i] = g.retRho(i);
        fields[n + i] = g.retPhi(i);
        fields[2 * n + i] = g.retE(i);
    }

    ofstream f(name, ios::binary);
    f.write((const char *)&h, sizeof(h));
    f.write((const char *)fields.data(), fields.size() * sizeof(double));
    f.write((const char *)plasma.data(), plasma.size() * sizeof(Particle));
    f.close();
    if (!f) throw runtime_error("could not write " + name + ", check the disk space and delete any partial file");
    cout << "saved " << name << endl;
}

// Restores the whole grid, and only this rank's share of the particles. The result is in normal memory,
// so a GPU version can call this and then copy plasma.data() and EData() to the device.
inline SnapHeader loadState(const string &name, const SnapHeader &want, Grid &g, vector<Particle> &plasma, int rank, int ranks)
{
    ifstream f(name, ios::binary);
    if (!f) throw runtime_error("cannot open " + name + ", run from the project root and create it with save first");

    SnapHeader h;
    f.read((char *)&h, sizeof(h));
    if (!f || memcmp(h.magic, want.magic, sizeof(h.magic)) != 0)
    {
        throw runtime_error(name + " is damaged or from another version, delete it and save it again");
    }
    sameSetting(name, "particles", h.total, want.total);
    sameSetting(name, "L", h.L, want.L);
    sameSetting(name, "dt", h.dt, want.dt);
    sameSetting(name, "A", h.A, want.A);
    sameSetting(name, "vb", h.vb, want.vb);
    sameSetting(name, "vth", h.vth, want.vth);
    sameSetting(name, "cells", h.cells, want.cells);
    sameSetting(name, "perCell", h.perCell, want.perCell);
    sameSetting(name, "mode", h.mode, want.mode);
    sameSetting(name, "step", h.step, want.step);
    sameSetting(name, "seed", h.seed, want.seed);
    sameSetting(name, "bytes per particle", h.particleBytes, want.particleBytes);

    // every rank checks the full size, so a file that was cut short is always refused
    size_t n = g.retCells();
    uint64_t particlesAt = sizeof(h) + 3 * n * sizeof(double);
    f.seekg(0, ios::end);
    streamoff size = f.tellg();
    if ((uint64_t)size != particlesAt + h.total * sizeof(Particle))
    {
        throw runtime_error(name + " has the wrong size, delete it and save it again");
    }

    vector<double> fields(3 * n);
    f.seekg(sizeof(h));
    f.read((char *)fields.data(), fields.size() * sizeof(double));

    size_t first = sliceStart(h.total, rank, ranks);
    plasma.resize(sliceStart(h.total, rank + 1, ranks) - first);
    f.seekg((streamoff)(particlesAt + first * sizeof(Particle)));
    f.read((char *)plasma.data(), plasma.size() * sizeof(Particle));
    if (!f) throw runtime_error("could not read " + name);

