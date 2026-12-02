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

    // reading skips Grid::wrap, and a particle outside [0, L) would make deposit write out of bounds
    for (size_t p = 0; p < plasma.size(); p++)
    {
        double x = plasma[p].retPos();
        if (!(x >= 0.0 && x < g.retLength())) throw runtime_error(name + " is damaged, a particle is outside the domain");
    }

    // phi and E depend only on rho, so solving again restores them
    copy(fields.begin(), fields.begin() + n, g.rhoData());
    g.fieldSolve();
    for (size_t i = 0; i < n; i++)
    {
        closeTo("phi", g.retPhi((int)i), fields[n + i]);
        closeTo("E", g.retE((int)i), fields[2 * n + i]);
    }
    return h;
}

// before timing, this version's deposit and measure must reproduce the checkpoint
inline void checkKernels(const Version &v, const SnapHeader &h, const Grid &g, const vector<Particle> &plasma)
{
    Grid rebuilt(PAPER_L, PAPER_N);
    v.deposit(rebuilt, plasma, h.total);
    for (int i = 0; i < g.retCells(); i++)
    {
        closeTo("rho from deposit", rebuilt.retRho(i), g.retRho(i));
    }

    Energy e = v.measure(g, plasma, h.total);
    closeTo("kinetic energy from measure", e.kinetic, h.energy.kinetic);
    closeTo("field energy from measure", e.field, h.energy.field);
    closeTo("momentum from measure", e.momentum, h.energy.momentum);
}

inline void makeDir(const char *name)
{
#ifdef _WIN32
    _mkdir(name);
#else
    mkdir(name, 0755);
#endif
}

inline double wallTime()
{
    return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();
}

// the loop in run(), without the output. Updates h and adds the seconds spent in each part to times.
inline void runSteps(const Version &v, SnapHeader &h, Grid &g, vector<Particle> &plasma, int steps, double times[4])
{
    for (int i = 0; i < steps; i++)
    {
        double start = wallTime();
        v.push(g, plasma);
        double pushed = wallTime();
        v.deposit(g, plasma, h.total);
        double deposited = wallTime();
        g.fieldSolve();
        double solved = wallTime();
        h.energy = v.measure(g, plasma, h.total);
        double measured = wallTime();

        times[0] += pushed - start;
        times[1] += deposited - pushed;
        times[2] += solved - deposited;
        times[3] += measured - solved;

        h.step++;
        double energy = h.energy.kinetic + h.energy.field;
        h.worstDrift = max(h.worstDrift, fabs(energy - h.startEnergy) / h.startEnergy);
    }
}

inline void saveSnapshots(const Version &v, const Setup &setup)
{
    if (v.ranks > 1 || v.attach) throw runtime_error("save needs a single process on the host, use ts_serial or ts_omp");
    makeDir(SNAP_DIR);

    // never replace a checkpoint by accident, earlier timings may depend on it
    for (int step : { 0, SNAP_STEP })
    {
        string name = snapName(setup, step);
        if (ifstream(name)) throw runtime_error(name + " already exists, delete it first to replace it");
    }

    Grid gnarl(PAPER_L, PAPER_N);
    SnapHeader h = snapHeader(gnarl, setup, 0);
    vector<Particle> plasma = initParticles(gnarl, setup);
    v.deposit(gnarl, plasma, h.total);
    gnarl.fieldSolve();
    h.energy = v.measure(gnarl, plasma, h.total);
    h.startEnergy = h.energy.kinetic + h.energy.field;
    saveState(snapName(setup, 0), h, gnarl, plasma);

    double times[4] = { 0.0, 0.0, 0.0, 0.0 };
    while (h.step < SNAP_STEP)
    {
        runSteps(v, h, gnarl, plasma, min(100, SNAP_STEP - h.step), times);
        cout << "step " << h.step << " of " << SNAP_STEP << endl;
    }
    saveState(snapName(setup, SNAP_STEP), h, gnarl, plasma);
}

const char *const TIMING_FILE = "output/timing.csv";

inline void appendTiming(const Version &v, const Setup &setup, const SnapHeader &h, int start, int steps, const double times[4], double loop)
{
    makeDir("output");
    const char *override = getenv("TS_TIMING_FILE");
    string path = override ? override : TIMING_FILE;
    bool fresh = !ifstream(path);
    ofstream f(path, ios::app);
    if (!f) throw runtime_error("could not write " + path);
    if (fresh) f << "version,threads,ranks,A,perCell,particles,t_start,steps,push_ms,deposit_ms,solve_ms,measure_ms,loop_s,mupdates_per_s,ke,fe,momentum\n";
    f << v.name << "," << v.threads << "," << v.ranks << "," << setup.A << "," << setup.perCell << "," << h.total << ","
      << start * DT << "," << steps;
    for (int i = 0; i < 4; i++) f << "," << 1e3 * times[i] / steps;
    f << "," << loop << "," << h.total * steps / loop / 1e6 << setprecision(12) << "," << h.energy.kinetic << ","
      << h.energy.field << "," << h.energy.momentum << "\n";
}

// with MPI the times are from rank 0, and deposit and measure include the MPI sums
inline void timeSnapshot(const Version &v, const Setup &setup, int start, int steps)
{
    Grid gnarl(PAPER_L, PAPER_N);
    vector<Particle> plasma;
    string name = snapName(setup, start);

    double before = wallTime();
    SnapHeader h = loadState(name, snapHeader(gnarl, setup, start), gnarl, plasma, v.rank, v.ranks);
    double loading = wallTime() - before;
    if (v.attach) v.attach(gnarl, plasma);
    checkKernels(v, h, gnarl, plasma);

    double times[4] = { 0.0, 0.0, 0.0, 0.0 };
    runSteps(v, h, gnarl, plasma, steps, times);
    if (v.rank != 0) return;

    const char *parts[4] = { "push", "deposit", "solve", "measure" };
    double loop = times[0] + times[1] + times[2] + times[3];
    cout << name << ", " << h.total << " particles" << endl;
    cout << fixed << setprecision(3) << "loading " << loading << " s, not included below" << endl;
    cout << steps << " steps, t = " << start * DT << " to " << h.step * DT << endl;
    for (int i = 0; i < 4; i++)
    {
        cout << setw(8) << parts[i] << setw(12) << 1e3 * times[i] / steps << " ms/step"
             << setw(9) << 100.0 * times[i] / loop << " %" << endl;
    }
    cout << setw(8) << "loop" << setw(12) << 1e3 * loop / steps << " ms/step, " << loop << " s in total" << endl;
    cout << h.total * steps / loop / 1e6 << " million particle updates/s" << endl;
    appendTiming(v, setup, h, start, steps, times, loop);

    // compare these between versions, they should agree to about 10 digits
    cout << setprecision(12) << "KE " << h.energy.kinetic << ", FE " << h.energy.field
         << ", momentum " << h.energy.momentum << endl;
    cout << defaultfloat << setprecision(6) << "worst relative energy drift since t = 0: " << h.worstDrift << endl;
}

// returns -1 if text is not a plain number, which the checks in snapshotCommand refuse
inline double readNumber(const char *text)
{
    char *end;
    double value = strtod(text, &end);
    return (end == text || *end != '\0') ? -1.0 : value;
}

// runs the save or time command in argv, returns the exit code
inline int snapshotCommand(const Version &v, int argc, char **argv)
{
    string command = argv[1];
    bool saving = command == "save" && argc == 4;
    bool timing = command == "time" && (argc == 5 || argc == 6);
    double A = argc > 2 ? readNumber(argv[2]) : -1.0;
    double perCell = argc > 3 ? readNumber(argv[3]) : -1.0;
    double t = argc > 4 ? readNumber(argv[4]) : 0.0;
    double steps = argc > 5 ? readNumber(argv[5]) : 100.0;

    if (!(saving || timing)
        || !(A == 0.0 || A == 0.1 || A == 0.5)
        || !(perCell >= 1.0 && perCell <= SNAP_MAX_PER_CELL && perCell == floor(perCell))
        || !(t == 0.0 || t == 25.0)
        || !(steps >= 1.0 && steps <= 1e6 && steps == floor(steps)))
    {
        cerr << "usage: " << argv[0] << " save <A> <perCell>\n"
             << "       " << argv[0] << " time <A> <perCell> <t> [steps]\n"
             << "  A        0.0, 0.1 or 0.5\n"
             << "  perCell  1 to " << SNAP_MAX_PER_CELL << ", 100 is 51k particles, 6400 is 3.3M, 51200 is 26M\n"
             << "  t        0 or 25\n"
             << "  steps    number of steps to time, default 100" << endl;
        return 1;
    }

    Setup setup;
    setup.A = A;
    setup.perCell = (int)perCell;
    try
    {
        if (saving) saveSnapshots(v, setup);
        else timeSnapshot(v, setup, (int)round(t / DT), (int)steps);
    }
    catch (const exception &e)
    {
        cerr << "snapshot error: " << e.what() << endl;
        return 1;
    }
    return 0;
}
