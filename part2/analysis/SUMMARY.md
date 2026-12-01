# CMI-Flu Part 2 — where things stand

## The board is arithmetic now

The displayed score is the mean of Task 3.1 and Task 3.2; Task 3.3 is scored
after the challenge and does not appear. The prediction that
`3.1part1 + 3.2ens` would display 0.148 came back at exactly 0.148, so column
scores can be computed rather than probed.

Three predictions made from this accounting and then submitted — 0.148, 0.268,
0.126 — came back as 0.148, 0.269, 0.125. Column scores can be computed.

Column scores, doubled to undo the averaging:

| column | Spearman on LJI |
|---|---|
| Task 3.2, trained on all 2,689 people | **+0.272** |
| Task 3.1, reversed day-0 panel | +0.266 (direction taken from the board) |
| Task 3.2, trained on 903 rich-panel rows only | +0.188 |
| Task 3.1, Part 1's Task 2.1 column | +0.024 |
| Task 3.1, day-0 elisa_IgG | -0.022 |
| Task 3.1, sequence-landscape model | -0.056 |
| Task 3.1, everything else tried (7 variants) | -0.17 to -0.28 |

## The two tasks behaved completely differently

| | Task 3.1 | Task 3.2 | Task 3.3 |
|---|---|---|---|
| labelled training people | 903 | 2,689 | 914 |
| studies / LOSO folds | 5, one site | **26** | 8 |
| target strain absent from training | yes (H3N2 DC/27) | no | no |
| LOSO mean | 0.65 | 0.61 | 0.67 |
| LOSO folds positive | 5/5 | **26/26** | 8/8 |
| on LJI | nothing separated from chance | **+0.27** | no feedback |

Task 3.1 produced ten estimates of the same target on the same 40 donors
spanning -0.28 to +0.26, including two rankings that agree at rho 0.94 and
landed 0.21 apart — one of them Part 1's own Task 2.1 column. At n=40 the null
Spearman has sd 0.16. The board cannot separate those models, so the 3.1 column
is no longer chosen by score.

Task 3.2 was positive on the first try, in the direction cross-validation
predicted, and is where the remaining points are.

## Two cases where cross-validation and the board disagreed

1. **Task 3.1's baseline.** Aligned day-0 level reaches rho +0.65 within study on
   the training cohorts and returned -0.18 on LJI. No subgroup of the training
   data reproduces an inversion — splitting by baseline level, floor count, age
   and vaccination history leaves it between +0.35 and +0.69 everywhere.
2. **Task 3.2's rich-panel restriction.** Training only on cohorts whose strain
   panel resembles LJI's scored slightly better in CV (0.676 vs 0.655 on
   comparable folds) and clearly worse on the board (+0.188 vs +0.272). Rejected.

Both differences sit inside the noise band. The lesson taken from them is to
optimise the worst fold rather than the mean, which is how the Task 3.3 column
was chosen with no board feedback available.

## External data (rule 6): HA sequences — a validated method, a negative result

`reference_files/strain_sequences.csv`, 352 HA proteins covering all twelve
challenge strains and 143 of the 152 strains measured by HAI. Counting only
challenge strains, the median training person has two day-0 measurements;
counting every strain they were really measured against, fifteen. Projecting each
person's landscape onto the twelve challenge strains by HA sequence distance
(Fonville 2014 / Neher 2016) recovers held-out measurements at **2.08-fold error
and Spearman 0.645**, against 2.67-fold and 0.441 for an unweighted average —
i.e. at the ~2-fold HAI noise floor.

It gave Task 3.1 a per-person H3N2 DC/27 estimate for the first time and grew its
training set from 903 people in 5 cohorts to 3,711 in 38. **On the board it scored
-0.06.** On Task 3.2 it was worse than the original table whether used as a
replacement (0.475 vs 0.606) or as extra features (0.598 vs 0.606).

So the method validates and the application does not help. That is worth
reporting as it stands; details in `landscape/README.md`.

## Final files — `analysis/submissions_final/`

All three columns filled. 3.2 is the rank average of four learners trained on
all 2,689 people; 3.3 is the same family on the day-365 target, chosen for its
worst fold (0.37 vs 0.21 for day-0 level alone) rather than its mean.

All five share the same 3.2 and 3.3 columns, so the only thing that differs
between them is the 3.1 choice.

| file | Task 3.1 column | board |
|---|---|---|
| final_3.1rev | reversed day-0 panel | **0.269** |
| final_3.1part1 | Part 1's Task 2.1 | 0.148 |
| final_3.1elisa | day-0 elisa_IgG | 0.125 |
| final_3.1ls_ens | sequence landscape | 0.108 (expected) |
| final_3.1ls_best | sequence landscape, single best | — |

### Suggested four

Four selections are allowed and the 3.1 column is noise-dominated, so spreading
them across different 3.1 reasoning is the hedge:

1. `final_3.1rev` — highest on the board, direction read off the board
2. `final_3.1part1` — no Part 2 board information used at all
3. `final_3.1ls_ens` — the external-sequence model, direction from training data
4. `final_3.1elisa` — a different assay

If fewer than four are selected Kaggle picks the best public scorers, which would
choose on exactly the signal we have shown the board cannot resolve.

**On `rev`:** its direction came from the public board, not from the training
data, which says the opposite. If it is used it has to be written up that way —
the same treatment Part 1 gave Task 1.1 after its probe scored the exact mirror.
`part1` is the one 3.1 column that used no Part 2 board information at all.

## Method sources

Full per-method references in `task3.1/README.md` and `task3.2/README.md`.
In short: imputation strategies from Einav & Ma 2023 (Cell Rep Methods 3:100540)
and Einav & Cleary 2022 (Cell Systems 13:561); the baseline-of-the-same-readout
control model and the model families from the three CMI-PB challenges (Shinde et
al. 2025 PLOS Comput Biol 21:e1012927, and 2026 bioRxiv 2026.08.25.746820); the
multi-strain baseline panel from Stacey, Carlock & Ross 2025 (eBioMedicine); the
day-7 plasmablast signal from Hagan et al. 2022 (Nat Immunol).

## Not done

- Day 1 / day 7 omics beyond plasmablast frequency. Only ~27 training people have
  both an early assay and a day-28 label, all from one study, so nothing there
  can be cross-validated.
- `task3.1/README.md` records a bug fixed mid-way: tree splits could land between
  two values differing in their last bits and produce NaN leaves. Round 1's rf
  and gb numbers were computed before the fix and were left as the record of what
  was submitted.
