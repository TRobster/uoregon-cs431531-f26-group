#include "run.hpp"
#include "snapshot.hpp"
#include "threaded.hpp"
#include <mpi.h>
#include <omp.h>

int myRank, numRanks;

void deposit(Grid &g, const vector<Particle> &plasma, size_t total)
{
    threadedDepositCharge(g, plasma, total);
    MPI_Allreduce(MPI_IN_PLACE, g.rhoData(), g.retCells(), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    g.addBackground();
}

Energy measureAll(const Grid &g, const vector<Particle> &plasma, size_t total)
{
    Energy e = threadedMeasure(g, plasma, total);
    double sums[2] = { e.kinetic, e.momentum };
    MPI_Allreduce(MPI_IN_PLACE, sums, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return { sums[0], e.field, sums[1] };
}

vector<Particle> gatherAll(const vector<Particle> &plasma, size_t total)
{
    vector<int> counts(numRanks), displs(numRanks);
    for (int r = 0; r < numRanks; r++)
    {
        size_t first = sliceStart(total, r, numRanks);
        counts[r] = (int)((sliceStart(total, r + 1, numRanks) - first) * sizeof(Particle));
        displs[r] = (int)(first * sizeof(Particle));
    }

    vector<Particle> all;
    if (myRank == 0) all.resize(total);
    MPI_Gatherv(plasma.data(), counts[myRank], MPI_BYTE, all.data(), counts.data(), displs.data(), MPI_BYTE, 0, MPI_COMM_WORLD);
    return all;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &myRank);
    MPI_Comm_size(MPI_COMM_WORLD, &numRanks);

    if (myRank == 0) cout << "ranks " << numRanks << ", omp threads " << omp_get_max_threads() << "\n" << endl;
    Version v = { threadedPush, deposit, measureAll, gatherAll, myRank, numRanks, "hybrid", omp_get_max_threads() };

    // save and time go to the checkpoint code, anything starting with - is a flag for the paper run
    if (argc > 1 && argv[1][0] != '-')
    {
        if (snapshotCommand(v, argc, argv) != 0) MPI_Abort(MPI_COMM_WORLD, 1);
    }
    else
    {
        // every rank parses the same arguments, so on bad input they all stop here together
        RunOptions opts;
        if (!parseRunOptions(argc, argv, opts, myRank == 0))
        {
            MPI_Finalize();
            return 1;
        }
        runPaper(v, opts);
    }

    MPI_Finalize();
}
