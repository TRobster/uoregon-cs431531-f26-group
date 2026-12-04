#include "run.hpp"
#include <chrono>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <filesystem>
#include <cstdlib>

const int PRINT_EVERY = 200;

static string tag(double A, int step)
{
    ostringstream s;
    s << "A" << fixed << setprecision(1) << A << "_t" << setprecision(0) << step * DT;
    return s.str();
}

void makeDir(const string &path)
{
    filesystem::create_directories(path);
}

static string vizPath(const string &name)
{
    const char *dir = getenv("TS_VIZ_DIR");
    string d = dir ? dir : "output/viz-paper";
    makeDir(d);
    return d + "/" + name;
}

static void writePhase(const string &name, const vector<Particle> &plasma)
{
    ofstream f(vizPath(name));
    f << "x,v\n";
    for (size_t p = 0; p < plasma.size(); p++)
    {
        f << plasma[p].retPos() << "," << plasma[p].retVel() << "\n";
    }
}

static void writeField(const string &name, const Grid &g)
{
    ofstream f(vizPath(name));
    f << "x,E,phi,rho\n";
    for (int i = 0; i < g.retCells(); i++)
    {
        f << g.nodePos(i) << "," << g.retE(i) << "," << g.retPhi(i) << "," << g.retRho(i) << "\n";
    }
}

static void writeSnapshot(const Version &v, const string &name, const vector<Particle> &plasma, size_t total)
{
    if (!v.gather)
    {
        writePhase(name, plasma);
        return;
    }
    vector<Particle> all = v.gather(plasma, total);
    if (v.rank == 0) writePhase(name, all);
}

static void printRow(int step, const Energy &e, const Grid &g)
{
    double maxE = 0.0;
    for (int i = 0; i < g.retCells(); i++)
    {
        maxE = max(maxE, fabs(g.retE(i)));
    }
    cout << setw(5) << step << setw(8) << step * DT << setw(13) << e.kinetic << setw(13) << e.field
         << setw(13) << e.kinetic + e.field << setw(13) << e.momentum << setw(13) << maxE << endl;
}

double wallTime()
{
    return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();
}

double readNumber(const char *text)
{
    char *end;
    double value = strtod(text, &end);
    return (end == text || *end != '\0') ? -1.0 : value;
}

bool validAmplitude(double A)
{
    return A == 0.0 || A == 0.1 || A == 0.5;
}

bool validPerCell(double perCell)
{
    return perCell >= 1 && perCell <= MAX_PER_CELL && perCell == floor(perCell);
}

// prints how to call the program, only on rank 0 so MPI runs don't print it once per rank
static bool usage(const char *prog, bool root)
{
    if (root)
    {
        cerr << "usage: " << prog << " [--per-cell N] [--amplitude A] [--no-csv]\n"
             << "  --per-cell N   particles per cell, 1 to " << MAX_PER_CELL << " (default 100)\n"
             << "                 100 is 51k particles, 6400 is 3.3M, 51200 is 26M\n"
             << "  --amplitude A  run only this A, 0.0, 0.1 or 0.5 (default: all three)\n"
             << "  --no-csv       write no CSV files, use this when timing\n"
             << "or:    " << prog << " save|time ...   checkpoint timing, run '" << prog << " save' for help" << endl;
    }
    return false;
}

bool parseRunOptions(int argc, char **argv, RunOptions &opts, bool root)
{
    for (int i = 1; i < argc; i++)
    {
        string arg = argv[i];

        if (arg == "--no-csv")
        {
            opts.csv = false;
        }
        else if (arg == "--per-cell" && i + 1 < argc)
        {
            double n = readNumber(argv[++i]);
            if (!validPerCell(n)) return usage(argv[0], root);
            opts.perCell = (int)n;
        }
        else if (arg == "--amplitude" && i + 1 < argc)
        {
            double A = readNumber(argv[++i]);
            if (!validAmplitude(A)) return usage(argv[0], root);
            opts.amplitudes = { A };
        }
        else
        {
            return usage(argv[0], root);
        }
    }
    return true;
}

size_t sliceStart(size_t total, int rank, int ranks)
{
    return total * rank / ranks;
}

static void run(const Version &v, const Setup &setup, bool csv)
{
    double A = setup.A;
    bool root = v.rank == 0;
    Grid gnarl(PAPER_L, PAPER_N);
    size_t total = (size_t)setup.perCell * gnarl.retCells();
    vector<Particle> plasma = initParticles(gnarl, setup, sliceStart(total, v.rank, v.ranks), sliceStart(total, v.rank + 1, v.ranks));

    int steps = (int)round(T_END / DT);
    int snapA = (int)round(25.0 / DT);
    int fieldStep = (int)round(10.0 / DT);

    if (root)
    {
        cout << "A = " << A << ", " << total << " particles, " << steps << " steps" << endl;
        cout << "step       t         KE           FE           total        momentum     max|E|" << endl;
    }

    v.deposit(gnarl, plasma, total);
    gnarl.fieldSolve();
    if (csv) writeSnapshot(v, "phase_" + tag(A, 0) + ".csv", plasma, total);

    Energy e0 = v.measure(gnarl, plasma, total);
    double worstDrift = 0.0;

    double start = wallTime();
    for (int step = 1; step <= steps; step++)
    {
        v.push(gnarl, plasma);
        v.deposit(gnarl, plasma, total);
        gnarl.fieldSolve();

        Energy e = v.measure(gnarl, plasma, total);
        double energy = e.kinetic + e.field;
        worstDrift = max(worstDrift, fabs(energy - (e0.kinetic + e0.field)) / (e0.kinetic + e0.field));

        if (root && (step % PRINT_EVERY == 0 || step == steps)) printRow(step, e, gnarl);
        if (csv && root && step == fieldStep) writeField("field_" + tag(A, step) + ".csv", gnarl);
        if (csv && (step == snapA || step == steps)) writeSnapshot(v, "phase_" + tag(A, step) + ".csv", plasma, total);
    }

    double loop = wallTime() - start;

    if (root)
    {
        cout << "loop time " << loop << " s, " << total * steps / loop / 1e6 << " million particle updates/s" << endl;
        cout << "worst relative energy drift " << worstDrift << "\n" << endl;
    }
}

void runPaper(const Version &v, const RunOptions &opts)
{
    for (double A : opts.amplitudes)
    {
        Setup setup;
        setup.A = A;
        setup.perCell = opts.perCell;
        run(v, setup, opts.csv);
    }
}
