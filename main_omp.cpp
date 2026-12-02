#include "run.hpp"
#include "snapshot.hpp"
#include "threaded.hpp"
#include <omp.h>

void deposit(Grid &g, const vector<Particle> &plasma, size_t total)
{
    threadedDepositCharge(g, plasma, total);
    g.addBackground();
}

int main(int argc, char **argv)
{
    cout << "omp threads " << omp_get_max_threads() << "\n" << endl;
    Version v = { threadedPush, deposit, threadedMeasure, nullptr, 0, 1, "omp", omp_get_max_threads() };
    if (argc > 1) return snapshotCommand(v, argc, argv);
    runPaper(v);
}
