#include "run.hpp"
#include "threaded.hpp"
#include <omp.h>

void deposit(Grid &g, const vector<Particle> &plasma, size_t total)
{
    threadedDepositCharge(g, plasma, total);
    g.addBackground();
}

int main()
{
    cout << "omp threads " << omp_get_max_threads() << "\n" << endl;
    runPaper({ threadedPush, deposit, threadedMeasure, nullptr, 0, 1 });
}
