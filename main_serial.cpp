#include "run.hpp"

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

int main()
{
    runPaper({ push, deposit, measure, nullptr, 0, 1 });
}
