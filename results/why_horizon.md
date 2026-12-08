# Why the diffusion policy tolerates long plans

## Open loop: plans vs the expert on 6000 unseen validation states

46% of these windows contain a grasp or release. Drift = distance between the hand path the model plans and the one the expert planned, if each were executed blindly. Gripper wrong = the model says open where the expert says close or vice versa. Plan jerk = how much the planned motion changes from step to step (expert: 0.0414).

| policy         |   drift_cm_step4 |   drift_cm_step8 |   drift_cm_step16 |   drift_cm_step16_at_grasp_or_release |   gripper_wrong_steps9_16 |   gripper_wrong_steps9_16_at_grasp_or_release |   speed_vs_expert_step16 |   gripper_undecided_steps1_8 |   gripper_undecided_steps9_16 |   plan_jerk |
|:---------------|-----------------:|-----------------:|------------------:|--------------------------------------:|--------------------------:|----------------------------------------------:|-------------------------:|-----------------------------:|------------------------------:|------------:|
| mlp            |           1.0747 |           2.2772 |            4.814  |                                5.2193 |                    0.1109 |                                        0.1816 |                   0.8229 |                       0.1213 |                        0.2194 |      0.0099 |
| mlp_1m         |           1.0787 |           2.279  |            4.8237 |                                5.2373 |                    0.1102 |                                        0.1797 |                   0.8263 |                       0.1197 |                        0.2152 |      0.01   |
| mlp_4m         |           1.0937 |           2.3445 |            4.9862 |                                5.5087 |                    0.1191 |                                        0.1959 |                   0.8383 |                       0.1116 |                        0.1862 |      0.0106 |
| mlp_corr       |           1.0845 |           2.2977 |            4.8317 |                                5.2669 |                    0.1129 |                                        0.1816 |                   0.8097 |                       0.1218 |                        0.2156 |      0.0099 |
| unet_bc        |           1.2203 |           2.5947 |            5.6147 |                                5.6148 |                    0.1229 |                                        0.202  |                   0.808  |                       0.1028 |                        0.155  |      0.0144 |
| diffusion      |           1.9881 |           4.191  |            8.368  |                                8.552  |                    0.174  |                                        0.2547 |                   0.9539 |                       0.068  |                        0.0649 |      0.0348 |
| diffusion_corr |           2.0178 |           4.2369 |            8.5352 |                                8.6949 |                    0.1766 |                                        0.2534 |                   0.957  |                       0.0686 |                        0.0682 |      0.0356 |

## Closed loop: 80 single-cube scenes, static target

|                        |   success |   missed_grasps_per_ep |   drops_per_ep |   median_err_mm |
|:-----------------------|----------:|-----------------------:|---------------:|----------------:|
| ('diffusion', 8)       |     1     |                  0.638 |          0.062 |           5.411 |
| ('diffusion', 16)      |     0.9   |                  2.475 |          0.288 |           8.777 |
| ('diffusion_corr', 8)  |     1     |                  1.088 |          0.038 |           4.532 |
| ('diffusion_corr', 16) |     0.85  |                  3.25  |          0.362 |          10.019 |
| ('mlp', 8)             |     0.988 |                  0.288 |          0.012 |           4.982 |
| ('mlp', 16)            |     0.675 |                  5.75  |          0.038 |           8.252 |
| ('mlp_1m', 8)          |     0.962 |                  0.675 |          0.075 |           4.682 |
| ('mlp_1m', 16)         |     0.8   |                  3.875 |          0.138 |           9.901 |
| ('mlp_4m', 8)          |     1     |                  0.288 |          0.112 |           4.328 |
| ('mlp_4m', 16)         |     0.888 |                  2.925 |          0.088 |           8.359 |
| ('mlp_corr', 8)        |     0.788 |                  0.125 |          0.012 |           4.949 |
| ('mlp_corr', 16)       |     0.762 |                  5.625 |          0.125 |          12.343 |
| ('unet_bc', 8)         |     0.962 |                  0.538 |          0.05  |           5.041 |
| ('unet_bc', 16)        |     0.75  |                  3.775 |          0.1   |           8.572 |

Failure causes:

|                        |   holding it on target, never let go |   let go / dropped it off target |   never grasped the cube |   on target, but gripper or cube not settled |   still holding the cube at time-out |   success |
|:-----------------------|-------------------------------------:|---------------------------------:|-------------------------:|---------------------------------------------:|-------------------------------------:|----------:|
| ('diffusion', 8)       |                                    0 |                                0 |                        0 |                                            0 |                                    0 |        80 |
| ('diffusion', 16)      |                                    1 |                                4 |                        3 |                                            0 |                                    0 |        72 |
| ('diffusion_corr', 8)  |                                    0 |                                0 |                        0 |                                            0 |                                    0 |        80 |
| ('diffusion_corr', 16) |                                    0 |                                3 |                        8 |                                            0 |                                    1 |        68 |
| ('mlp', 8)             |                                    0 |                                0 |                        1 |                                            0 |                                    0 |        79 |
| ('mlp', 16)            |                                    2 |                                0 |                       24 |                                            0 |                                    0 |        54 |
| ('mlp_1m', 8)          |                                    0 |                                0 |                        3 |                                            0 |                                    0 |        77 |
| ('mlp_1m', 16)         |                                    0 |                                1 |                       15 |                                            0 |                                    0 |        64 |
| ('mlp_4m', 8)          |                                    0 |                                0 |                        0 |                                            0 |                                    0 |        80 |
| ('mlp_4m', 16)         |                                    2 |                                2 |                        5 |                                            0 |                                    0 |        71 |
| ('mlp_corr', 8)        |                                   16 |                                0 |                        0 |                                            1 |                                    0 |        63 |
| ('mlp_corr', 16)       |                                    1 |                                0 |                       17 |                                            0 |                                    1 |        61 |
| ('unet_bc', 8)         |                                    0 |                                1 |                        2 |                                            0 |                                    0 |        77 |
| ('unet_bc', 16)        |                                    3 |                                6 |                       11 |                                            0 |                                    0 |        60 |

