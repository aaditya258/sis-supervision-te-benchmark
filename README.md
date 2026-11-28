# Bypass-aware integrity supervision for safety instrumented systems

Code, data and manuscript for a simulation study of a cybersecurity supervision method for safety instrumented systems (SIS), granted as Indian patent IN611347 B1. The study places a seven-function SIS layer on the Tennessee Eastman (TE) process and compares the patented residual risk score, a non-compensatory refinement and conventional baselines over 1000 simulated plant-years.

## Main findings

- The patent's linear residual risk score is compensatory. It alerts on 15% of logic changes hidden behind a bypass and ranks configuration drift as low severity.
- A non-compensatory refinement (integrity floor, drift-during-bypass coupling, protection-chain rule) alerts on 99.5% of abnormal episodes. A bypass-management tool combined with checksum monitoring reaches 80.0%. Both raise 0.19 false alerts per function-year.
- The coupling does not detect more malicious changes than checksum monitoring. It cuts top-tier change alerts from 4.35 to 1.47 per plant-year at 77% precision against 69%. This advantage disappears if more than about half of undocumented benign changes are made during bypasses.
- The score orders governance state, not risk: rank correlation with a LOPA reference is 0.06, rising to 0.68 when weighted by function criticality.
- A malicious change inside an authorised change window and an in-memory implant that leaves the checksum unchanged defeat every method.

## Repository layout

| Path | Content |
|---|---|
| `code/` | Simulation, experiments, analysis, figures and tables |
| `data/te/` | 90 closed-loop TE trajectories (`.npz`) used as the process layer |
| `data/te_ie_summary.json` | SIF catalogue and initiating-event data extracted from the trajectories |
| `data/te_simulator_version.txt` | Commit of the TE simulator used |
| `results/` | Result tables (`T*.csv`), figure data (`F*_data*`), raw Monte Carlo and soft-PLC output |
| `figures/` | Figures F1-F11 as vector PDF and 600-dpi PNG |
| `manuscript/` | LaTeX manuscript (Elsevier `elsarticle`), flat layout, ready for Overleaf |
| `docs/` | Research-gap analysis and an annotated bibliography with verification status |
| `run_all.sh` | Regenerates every result from scratch |

### Code

| File | Purpose |
|---|---|
| `te_library.py` | Closed-loop TE runs with standard disturbances and forced control-valve failures |
| `sif_catalogue.py` | SIF definitions; extraction of demand chains and operator response times |
| `sis_sim.py` | Plant-year generator, LOPA reference, all supervision methods and baselines |
| `run_experiments.py` | Monte Carlo runs, assumption sweeps, Sobol weight sensitivity |
| `softplc_passivity.py` | Soft safety PLC with a read-only Modbus/TCP map, passive tap, HMI and supervisor |
| `analyse.py` | Result tables |
| `make_figures.py` | Figures |
| `make_tables.py` | LaTeX versions of the manuscript tables, for checking after a rerun |

### Result tables

| File | Content |
|---|---|
| `T0_setup.json` | Parameters, AHP weights, demand rates, interdependent SIF pairs |
| `T_te_disturbance_screening.csv` | 24-h screening of the 20 TE disturbances |
| `T_te_initiating_events.csv` | Valve-failure initiating events, demand chains, response times |
| `T1_episode_counts.csv` | Episodes per class |
| `T2_detection.csv`, `T2b_flood_by_intensity.csv` | Detection rate and delay by scenario and method |
| `T3_false_alerts.csv` | False alerts and their causes |
| `T4_severity_by_scenario.csv` | Highest severity and advisory level reached |
| `T5_ranking.csv`, `T5b_tier_precision.csv` | Ranking quality and alert precision by tier |
| `T6_lead_time.csv` | Escalation lead time before window expiry |
| `T7_lopa_agreement.csv`, `T7b_lopa_by_advisory.csv` | Agreement with the LOPA reference |
| `T8_latent_exposure.csv` | Latent time of a compromised SIF and expected unmitigated events |
| `T9_ablation.csv` | Ablation of the refined method |
| `T10_adversarial_and_feed_loss.csv` | Adversarial cases and data-feed loss |
| `T11_sobol_*.csv`, `T11b_weight_ranges.csv` | Weight sensitivity |
| `T12_assumption_sensitivity.csv` | Sensitivity to operating assumptions |
| `T13_softplc_passivity.csv`, `T13b_softplc_run_pair_ks.csv` | Soft-PLC passivity test |

## Reproducing the results

```sh
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
sh run_all.sh
```

`run_all.sh` clones the TE simulator ([jkitchin/tennessee-eastman-profbraatz](https://github.com/jkitchin/tennessee-eastman-profbraatz), BSD-3-Clause) into `ext/`, which is not tracked. Seeds are fixed, so the Monte Carlo tables reproduce exactly. Soft-PLC timings depend on the host.

To use the trajectories already in `data/te/` and skip the TE runs, start from `python code/run_experiments.py main 1000 1 results/raw_mc_seed1`.

## Manuscript

`manuscript/` compiles as is: `pdflatex main`, `bibtex main`, then `pdflatex main` twice. On Overleaf, upload the folder (or `SIS_manuscript_overleaf.zip`) and set `main.tex` as the main document. Tables are written inline in `main.tex`, and figures sit next to it.

## Validation of the process layer

| Check | Published Braatz TE data | This study |
|---|---|---|
| Reactor pressure, normal operation | 2705.4 kPa (sd 5.3) | 2707.5 kPa (sd 8.7) |
| Reactor temperature | 120.40 C | 120.40 C |
| Reactor / separator / stripper level | 75.0 / 50.1 / 50.0 % | 75.0 / 50.0 / 50.0 % |
| IDV(6) time to 3000 kPa shutdown limit | 5.85-5.9 h | 5.77 h |

The SIS layer itself (bypasses, changes, attacks) is simulated from assumed rates listed in the manuscript and in `code/sis_sim.py`. No public dataset of SIS bypass or integrity events exists to validate it against.

## Limitations

- All SIS-layer events are simulated. Most rates are assumptions, and `T12` shows how the main ones change the results.
- Standard values (SIL bands, initiating-event frequency, operator-response credit) should be checked against IEC 61511 and CCPS LOPA before citing.
- Checksums are self-reported by the controller and can be defeated by firmware-level compromise.
- TRITON did not use a bypass as cover; the bypass-masked scenario is an extrapolated threat pattern.
- The LOPA reference shares inputs with the score, so agreement with it is a consistency check.
- Electrical isolation and the effect of a supervisor hardware fault were not tested. The soft PLC runs on a general-purpose OS.

## Citation

See `CITATION.cff`. The method is described in Indian patent IN611347 B1 (National Institute of Technology Jamshedpur, 2026).

## Licence

No licence has been chosen yet. Until one is added, all rights are reserved by the authors.
