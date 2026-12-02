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

    // save and time go to the checkpoint code, anything starting with - is a flag for the paper run
    if (argc > 1 && argv[1][0] != '-') return snapshotCommand(v, argc, argv);

    RunOptions opts;
    if (!parseRunOptions(argc, argv, opts, true)) return 1;
    runPaper(v, opts);
}
