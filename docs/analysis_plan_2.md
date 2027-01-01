# Second analysis plan, written 22 December 2026 after the first round and before any result of this round

What the first round already showed is marked "seen"; those results suggested the hypotheses and cannot confirm them.

| Section of the paper | Hypothesis | File | Supported if |
|---|---|---|---|
| Module A, level | Between individuals the GPR layer compresses variability (CI > 0) in every tissue | 08_gain/cohorts.csv: CI_control, _lo | lower limit > 0 in at least 90% of cohorts |
| Module A, regimes | Tumors put more variability into the network than neurodegeneration (seen: 20/20 against 7/15 positive) | 08_gain, 12_tests: source | permutation p < 0.05 over independent units; holds for source_robust and in matched patients |
| Module A, gain | Disease leaves the compression ratio nearly unchanged (seen) | gain, gain_lo, gain_hi | abs(gain) < 0.2 with interval inside +-0.4 in most cohorts; otherwise say where it changes |
| Module A, specificity | The tumor increase is larger for metabolic than for matched genes | source_p_pseudo | same direction and p < 0.05 in at least 10 of 14 TCGA projects; if not, call it transcriptome-wide |
| Cell types | Isozyme switching in AD neurons replicates beyond matched genes (replication seen, specificity not) | 09_switch/between_cohorts.csv | p_pseudo < 0.05 for ROSMAP against both SEA-AD regions |
| Mechanism | Isozymes co-vary for biological reasons, not read confusion | 10_pairs: isozymes_other_family, protein layer | mean_r above both controls (p < 0.05) for pairs of different families, and at the protein level |
| Module B | Enzymes and their own metabolites are coupled more than distant pairs | 11_network/distance_profiles.csv: local, p_local | META_tumors, disease samples, p_local < 0.05 on both graphs; ND the same on its own |
| Module B, direction | Producing and consuming enzymes couple with opposite tendency | 11_network/producing_vs_consuming.csv | difference > 0, p < 0.05 in META_tumors |
| Causal, functional | As in the first plan (H5, H6) | 04_perturb, 05_depmap | as in the first plan |

Primary network Recon3D. Primary variant "raw"; "pc" (leading components removed) is a sensitivity analysis.
AD1 and AD2 are the only independent neurodegeneration cohorts with metabolomes, so their meta-analysis has little power.

## Conditioning algorithm (canal/prep.py), fixed before it was run on any real cohort

The number of hidden factors is chosen per cohort without the disease label and without metabolic genes. Settings are not changed
after seeing disease results. Both versions, "adjusted" (known covariates only) and "conditioned", are always reported.

| Question | File | Accepted as an improvement if |
|---|---|---|
| Does it recover biology it was not tuned on? | 13_prep/cohorts.csv: held_out_before, held_out_after | higher in at least 80% of cohorts |
| Does it find planted effects in real samples? | 13_prep/benchmark_summary.csv: power, auroc | power for route entropy and coordination rises on average |
| Does it stay honest? | same file: false_positive_rate, fdr | false positives within 4 to 6%, FDR at most 6% on average |
| Do real findings replicate better? | 09_switch/between_cohorts.csv, variant conditioned against adjusted | rho minus rho_pseudo rises for ROSMAP against SEA-AD |

If the second or third row fails, the paper uses the "adjusted" version. Simulations with planted hidden factors (8 data sets per sample size, written
before this plan) gave: route entropy power 0.17 to 0.54 (160 samples) and 0.37 to 0.72 (300 samples), false positives 5%.
A first design of the algorithm gave 28% false positives in these simulations and was discarded.

## Amendment, 23 December 2026, after round 2 and before any result of the switch stage

The switch stage stopped with an error, so none of its results were seen. Two changes to its code: a gene that thins to zero in one draw is kept as zero
instead of stopping the run, and only genes detected in at least 20% of individuals in every compared cohort are used. The criteria above are unchanged.
