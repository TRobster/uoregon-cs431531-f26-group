#include "run.hpp"
#include "snapshot.hpp"

void push(const Grid &g, vector<Particle> &plasma)
{
    for (size_t p = 0; p < plasma.size(); p++)
    {
        pushParticle(g, plasma[p]);
    }
}

void deposit(Grid &g, const vector<Particle> &plasma, size_t total)
{
    g.depositCharge(plasma, total);
    g.addBackground();
}

int main(int argc, char **argv)
{
    Version v = { push, deposit, measure, nullptr, 0, 1, "serial", 1 };

    // save and time go to the checkpoint code, anything starting with - is a flag for the paper run
    if (argc > 1 && argv[1][0] != '-') return snapshotCommand(v, argc, argv);

    RunOptions opts;
    if (!parseRunOptions(argc, argv, opts, true)) return 1;
    runPaper(v, opts);
}
