#include "run.hpp"
#include <fstream>
#include <sstream>
#include <iomanip>
#include <filesystem>
#include <cstdlib>

const double T_END = 50.0;
const int PRINT_EVERY = 200;

static string tag(double A, int step)
{
    ostringstream s;
    s << "A" << fixed << setprecision(1) << A << "_t" << setprecision(0) << step * DT;
    return s.str();
}

static string vizPath(const string &name)
{
    const char *dir = getenv("TS_VIZ_DIR");
    string d = dir ? dir : "output/viz-paper";
    filesystem::create_directories(d);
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

size_t sliceStart(size_t total, int rank, int ranks)
{
    return total * rank / ranks;
}

static void run(const Version &v, const Setup &setup)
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

    if (v.attach) v.attach(gnarl, plasma);
    v.deposit(gnarl, plasma, total);
    gnarl.fieldSolve();
    writeSnapshot(v, "phase_" + tag(A, 0) + ".csv", plasma, total);

    Energy e0 = v.measure(gnarl, plasma, total);
    double worstDrift = 0.0;

    for (int step = 1; step <= steps; step++)
    {
        v.push(gnarl, plasma);
        v.deposit(gnarl, plasma, total);
        gnarl.fieldSolve();

        Energy e = v.measure(gnarl, plasma, total);
        double energy = e.kinetic + e.field;
        worstDrift = max(worstDrift, fabs(energy - (e0.kinetic + e0.field)) / (e0.kinetic + e0.field));

        if (root && (step % PRINT_EVERY == 0 || step == steps)) printRow(step, e, gnarl);
        if (root && step == fieldStep) writeField("field_" + tag(A, step) + ".csv", gnarl);
        if (step == snapA || step == steps) writeSnapshot(v, "phase_" + tag(A, step) + ".csv", plasma, total);
    }

    if (root) cout << "worst relative energy drift " << worstDrift << "\n" << endl;
}

void runPaper(const Version &v)
{
    double amplitudes[] = { 0.0, 0.1, 0.5 };
    for (double A : amplitudes)
    {
        Setup setup;
        setup.A = A;
        run(v, setup);
    }
}
