# Evaluation summary

All numbers are closed-loop rollouts in simulation on held-out scenes. Success = every cube within 2 cm of its target, on the table, gripper open, held for 5 steps before the time limit. Intervals in figures are 95% Wilson intervals.

## A. Static targets (k = 8)

|                  |   episodes |   success |   median_final_err_mm |   mean_steps_when_successful |
|:-----------------|-----------:|----------:|----------------------:|-----------------------------:|
| ('diffusion', 1) |        100 |      1    |                 5.383 |                       83.19  |
| ('diffusion', 2) |        100 |      1    |                 7.974 |                      189.84  |
| ('diffusion', 3) |        100 |      0.98 |                 9.387 |                      289.571 |
| ('expert', 1)    |        100 |      1    |                 3.031 |                       51.17  |
| ('expert', 2)    |        100 |      1    |                 4.668 |                      112.57  |
| ('expert', 3)    |        100 |      1    |                 5.254 |                      171.11  |
| ('mlp', 1)       |        100 |      0.97 |                 5.106 |                       65.691 |
| ('mlp', 2)       |        100 |      0.96 |                 6.279 |                      151.75  |
| ('mlp', 3)       |        100 |      0.9  |                 7.537 |                      221.8   |

## B. One cube, target moved mid-episode (RQ1, k = 8)

| policy    |   episodes |   success |   median_final_err_mm |   recovery_s |   model_calls |   infer_ms_per_call |
|:----------|-----------:|----------:|----------------------:|-------------:|--------------:|--------------------:|
| diffusion |        360 |     0.994 |                 5.421 |        2.061 |        14.797 |               12.28 |
| expert    |        360 |     1     |                 3.144 |        1.027 |         0     |              nan    |
| mlp       |        360 |     0.872 |                 5.281 |        2.125 |        17.747 |                0.14 |

By correction timing:

| policy    |   placed |   reach |   transport |
|:----------|---------:|--------:|------------:|
| diffusion |    1     |   1     |       0.983 |
| expert    |    1     |   1     |       1     |
| mlp       |    0.692 |   0.958 |       0.967 |

By correction size (m):

| policy    |   0.05 |   0.1 |   0.2 |
|:----------|-------:|------:|------:|
| diffusion |  0.992 |  1    | 0.992 |
| expert    |  1     |  1    | 1     |
| mlp       |  0.833 |  0.85 | 0.933 |

Paired comparison at k = 8 over the same 360 scene/correction pairs: diffusion succeeded where the MLP failed in 46, the MLP succeeded where diffusion failed in 2.

## B. Replanning-rate sweep (RQ2)

| policy    |   k |   episodes |   correction_issued |   success |   reaction_ms |   recovery_s |   model_calls |   compute_ms_per_episode |
|:----------|----:|-----------:|--------------------:|----------:|--------------:|-------------:|--------------:|-------------------------:|
| diffusion |   1 |        360 |               0.994 |     0.994 |         0     |        1.1   |        67.922 |                  872.773 |
| diffusion |   2 |        360 |               0.997 |     0.997 |        20.613 |        1.209 |        36.492 |                  470.573 |
| diffusion |   4 |        360 |               0.992 |     0.992 |        61.176 |        1.391 |        22.019 |                  281.568 |
| diffusion |   8 |        360 |               0.994 |     0.994 |       120.335 |        2.061 |        14.797 |                  181.738 |
| diffusion |  16 |        360 |               0.969 |     0.906 |       324.023 |        4.037 |        14.131 |                  170.193 |
| mlp       |   1 |        360 |               1     |     0.989 |         0     |        1.109 |        68.094 |                    7.041 |
| mlp       |   2 |        360 |               1     |     0.997 |        22.333 |        1.163 |        33     |                    3.842 |
| mlp       |   4 |        360 |               1     |     0.983 |        56.778 |        1.396 |        19.719 |                    2.565 |
| mlp       |   8 |        360 |               0.981 |     0.872 |       123.173 |        2.125 |        17.747 |                    2.508 |
| mlp       |  16 |        360 |               0.775 |     0.5   |       336.115 |        2.955 |        18.272 |                    2.904 |

Event-triggered replanning (plan is thrown away the moment a target moves):

| policy    |   k |   success |   reaction_ms |   recovery_s |   calls |
|:----------|----:|----------:|--------------:|-------------:|--------:|
| diffusion |   8 |     0.994 |             0 |        1.974 |  14.917 |
| diffusion |  16 |     0.925 |             0 |        3.473 |  13.583 |
| mlp       |   8 |     0.894 |             0 |        2.017 |  16.947 |
| mlp       |  16 |     0.522 |             0 |        3.405 |  18.533 |

Control - same scenes and time limit, target never moved (success by k):

| policy    |   1 |   2 |   4 |     8 |    16 |
|:----------|----:|----:|----:|------:|------:|
| diffusion |   1 |   1 |   1 | 1     | 0.925 |
| mlp       |   1 |   1 |   1 | 0.975 | 0.725 |

Failure rate by correction type (both learned policies, all k):

| phase     |   0.05 |   0.1 |   0.2 |
|:----------|-------:|------:|------:|
| reach     |  0.025 | 0.06  | 0.045 |
| transport |  0.068 | 0.058 | 0.058 |
| placed    |  0.15  | 0.135 | 0.1   |

## C. Three cubes, one target moved by 10 cm while the last cube is being carried

corr_cube 0 = an already-placed cube must be re-done; corr_cube 2 = the cube in the gripper is redirected. `corrected` = share of episodes in which the trigger state was reached, so the correction was actually issued (episodes where it never fired count as failures in `success`). `bystander_shift` = how far the already-placed cubes whose targets did NOT change ended up from where they were.

|                  |   episodes |   corrected |   success |   success_when_corrected |   bystander_shift_mm_median |   bystander_shift_mm_max |
|:-----------------|-----------:|------------:|----------:|-------------------------:|----------------------------:|-------------------------:|
| ('diffusion', 0) |         60 |       0.917 |     0.917 |                    1     |                       0.047 |                    7.448 |
| ('diffusion', 2) |         60 |       0.917 |     0.917 |                    1     |                       0.019 |                   16.449 |
| ('expert', 0)    |         60 |       1     |     1     |                    1     |                       0.034 |                    0.168 |
| ('expert', 2)    |         60 |       1     |     1     |                    1     |                       0.015 |                    0.077 |
| ('mlp', 0)       |         60 |       0.917 |     0.867 |                    0.945 |                       0.059 |                   14.675 |
| ('mlp', 2)       |         60 |       0.883 |     0.85  |                    0.962 |                       0.032 |                    0.901 |

## Models

| model     |   params |   epoch |   train_loss |   val_loss |   val_action_mse |   seconds |
|:----------|---------:|--------:|-------------:|-----------:|-----------------:|----------:|
| mlp       |   834624 |      30 |       0.0773 |     0.0924 |           0.0625 |   63.3567 |
| diffusion |  1155364 |      30 |       0.043  |     0.0613 |           0.1431 |  902.544  |

