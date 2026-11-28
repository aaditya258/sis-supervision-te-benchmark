#!/bin/sh
# Reproduces every result table and figure from scratch.
# Requires Python 3.10+ and the packages in requirements.txt, plus git.
# The Tennessee Eastman simulator is fetched from GitHub (BSD-3-Clause); the commit used is in data/te_simulator_version.txt.
# Total run time on one core: roughly 2-3 hours.
set -e
[ -d ext/tep ] || git clone https://github.com/jkitchin/tennessee-eastman-profbraatz ext/tep
S=ext/tep/src
mkdir -p data/te results figures results/latex_tables
# 1. Process layer: disturbance screening and control-valve failures (about 25 min)
python code/te_library.py $S data/te 24 1 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20
python code/te_library.py $S data/te 12 1,2,3 mv10=0 mv10=100 mv11=0 mv11=100 mv6=0 mv6=100 mv7=0 mv7=100 mv8=0 mv8=100 mv9=0 mv9=100 mv5=0 mv5=100 mv1=0 mv1=100 mv2=0 mv2=100 mv3=0 mv3=100 mv4=0 mv4=100 6 18
python code/sif_catalogue.py data/te data/te_ie_summary.json results/T_te_initiating_events.csv
# 2. SIS layer: 1000 plant-years, assumption sweeps, Sobol weight sensitivity
python code/run_experiments.py main 1000 1 results/raw_mc_seed1
python code/run_experiments.py sens 100 11 results/T12_assumption_sensitivity.csv
python code/run_experiments.py sobol 8 128 21 results/T11_sobol
# 3. Soft-PLC passivity test (run on an otherwise idle machine; timings vary by host)
python code/softplc_passivity.py results 30 5
# 4. Tables and figures
python code/analyse.py results
python code/make_figures.py results figures data/te
python code/make_tables.py results results/latex_tables
