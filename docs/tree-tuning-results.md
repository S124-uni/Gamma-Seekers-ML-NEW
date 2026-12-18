# Decision Tree and Random Forest tuning record

## Original GridSearchCV runs

Both searches used the same 13,233 training records and five stratified folds with shuffle enabled and seed 42. Candidate selection used mean CV macro F1. Accuracy was recorded on the same folds.

| Original search | Candidates | CV fits | Best mean CV macro F1 | Mean CV accuracy at winner | Search and refit time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Decision Tree | 192 | 960 | 0.821310 | 0.843498 | 117.41 s |
| Random Forest | 162 | 810 | 0.860618 | 0.877428 | 2711.04 s |

The Decision Tree winner used `criterion=gini`, `max_depth=10`, `min_samples_leaf=2`, and `min_samples_split=20`. The Random Forest winner used `n_estimators=200`, `max_depth=None`, `max_features=sqrt`, `min_samples_leaf=1`, and `min_samples_split=5`. The equivalent `log2` configuration tied for first. Both consider three features per split with ten inputs.

The tables below transcribe the available original top-ten output at its reported precision. The full historical candidate and per-fold arrays are unavailable. Equal ranks represent ties.

### Decision Tree

| Rank | Criterion | Depth | Min leaf | Min split | Mean macro F1 | Macro F1 SD | Mean accuracy |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | gini | 10 | 2 | 20 | 0.821310 | 0.006120 | 0.843498 |
| 2 | gini | 10 | 1 | 20 | 0.821230 | 0.006734 | 0.843347 |
| 3 | gini | 10 | 10 | 2 | 0.820723 | 0.006760 | 0.842818 |
| 3 | gini | 10 | 10 | 5 | 0.820723 | 0.006760 | 0.842818 |
| 3 | gini | 10 | 10 | 10 | 0.820723 | 0.006760 | 0.842818 |
| 3 | gini | 10 | 10 | 20 | 0.820723 | 0.006760 | 0.842818 |
| 7 | gini | 10 | 5 | 20 | 0.820715 | 0.005819 | 0.842969 |
| 8 | entropy | 10 | 5 | 20 | 0.820597 | 0.004883 | 0.843875 |
| 9 | gini | 10 | 1 | 2 | 0.819898 | 0.006433 | 0.842591 |
| 10 | entropy | 10 | 1 | 20 | 0.819882 | 0.005438 | 0.843498 |

### Random Forest

| Rank | Depth | Max features | Min leaf | Min split | Trees | Mean macro F1 | Macro F1 SD | Mean accuracy | Accuracy SD |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | None | sqrt | 1 | 5 | 200 | 0.860618 | 0.004664 | 0.877428 | 0.004314 |
| 1 | None | log2 | 1 | 5 | 200 | 0.860618 | 0.004664 | 0.877428 | 0.004314 |
| 3 | None | sqrt | 1 | 10 | 300 | 0.860396 | 0.004563 | 0.877201 | 0.004477 |
| 3 | None | log2 | 1 | 10 | 300 | 0.860396 | 0.004563 | 0.877201 | 0.004477 |
| 5 | None | sqrt | 1 | 2 | 300 | 0.860278 | 0.004316 | 0.877352 | 0.004108 |
| 5 | None | log2 | 1 | 2 | 300 | 0.860278 | 0.004316 | 0.877352 | 0.004108 |
| 7 | 20 | sqrt | 1 | 2 | 200 | 0.860036 | 0.003176 | 0.877126 | 0.003118 |
| 7 | 20 | log2 | 1 | 2 | 200 | 0.860036 | 0.003176 | 0.877126 | 0.003118 |
| 9 | None | sqrt | 1 | 10 | 200 | 0.859960 | 0.004897 | 0.876824 | 0.004837 |
| 9 | None | log2 | 1 | 10 | 200 | 0.859960 | 0.004897 | 0.876824 | 0.004837 |

## Reconstructed fixed-configuration CV

The tuned artifact sidecars record a separate verification run that evaluated each already-selected winner on the same training folds and fitted it on the complete training partition. The fixed-configuration scores reproduced the winning search scores above. The sidecars label the verification duration as `fixed_configuration_cv_and_refit_seconds`. The held-out metrics are stored separately from CV results.

For future searches, the training page downloads the complete `cv_results_` data, including per-fold scores, aggregates, ranks, and timing, together with the grid, refit metric, and best candidate. Live tuned-model saves include the same record.
