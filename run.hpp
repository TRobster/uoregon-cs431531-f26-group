#pragma once
#include "sim.hpp"

struct Version
{
    void (*push)(const Grid &g, vector<Particle> &plasma);
    void (*deposit)(Grid &g, const vector<Particle> &plasma, size_t total);
    Energy (*measure)(const Grid &g, const vector<Particle> &plasma, size_t total);
    vector<Particle> (*gather)(const vector<Particle> &plasma, size_t total);
    int rank;
    int ranks;
    const char *name;
    int threads;
};

// most particles per cell we allow, 51200 x 512 cells = 26,214,400 particles (419 MB)
const int MAX_PER_CELL = 51200;

// options for the paper run, set from the command line
struct RunOptions
{
    int perCell = 100;                              // 100 x 512 cells = 51,200 particles
    bool csv = true;                                // write the phase and field CSV files
    vector<double> amplitudes = { 0.0, 0.1, 0.5 };  // which values of A to run
};

// reads --per-cell, --amplitude and --no-csv, prints usage and returns false on bad input
bool parseRunOptions(int argc, char **argv, RunOptions &opts, bool root);

// seconds on a steady clock, only the difference between two calls means anything
double wallTime();

// creates the folder and any missing parent folders, does nothing if it already exists
void makeDir(const string &path);

// returns -1 if text is not a plain number
double readNumber(const char *text);

// the inputs the paper run and the checkpoints accept: one of the paper's three amplitudes,
// and a whole number of particles per cell from 1 to MAX_PER_CELL
bool validAmplitude(double A);
bool validPerCell(double perCell);

size_t sliceStart(size_t total, int rank, int ranks);

// runs the paper's cases, by default all three amplitudes at 100 particles per cell with CSV output
void runPaper(const Version &v, const RunOptions &opts = RunOptions());
