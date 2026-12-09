#include "threaded.hpp"

/*
Authors: Hayden Rivas, Trevor Robbins, Greg Morrison
Class: CS431 
Professor: Choi
Project: OpenMP Parallel Port of Code
*/

void threadedPush(const Grid &g, vector<Particle> &plasma)
{
    int count = (int)plasma.size();

    #pragma omp parallel for
    for (int p = 0; p < count; p++)
    {
        pushParticle(g, plasma[p]);
    }
}

void threadedDepositCharge(Grid &g, const vector<Particle> &plasma, size_t total)
{
    int n = g.retCells();
    int count = (int)plasma.size();
    double w = g.chargeWeight(total);

    g.clearRho();
    double *rho = g.rhoData();

    #pragma omp parallel
    {
        vector<double> local(n, 0.0);

        #pragma omp for
        for (int p = 0; p < count; p++)
        {
            g.scatter(local.data(), plasma[p], w);
        }

        #pragma omp critical
        for (int i = 0; i < n; i++)
        {
            rho[i] += local[i];
        }
    }
}

Energy threadedMeasure(const Grid &g, const vector<Particle> &plasma, size_t total)
{
    int count = (int)plasma.size();
    double m = macroMass(g, total);
    double ke = 0.0, mom = 0.0;

    #pragma omp parallel for reduction(+ : ke, mom)
    for (int p = 0; p < count; p++)
    {
        double v = plasma[p].retVel();
        ke += v * v;
        mom += v;
    }
    return { 0.5 * m * ke, g.fieldEnergy(), m * mom };
}
