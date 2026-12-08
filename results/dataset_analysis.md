# What is in the demonstrations

## plain (training data of the main models)

- 3000 episodes, 494816 steps; expert success 99.3% (21 failures).
- Share of steps by situation: reaching 37.1%, carrying 54.7%, done/waiting 8.1%.
- The gripper lets go of a cube 6213 times. **After 113 of those releases (1.82%) the cube still had to be moved again** — the situation a user's correction after placing creates.

Re-grasps (the expert lost or had to re-take a cube) by injected noise level:

|   noise |   episodes |   share_with_regrasp |   regrasps |
|--------:|-----------:|---------------------:|-----------:|
|     0   |       1035 |                0     |          0 |
|     0.1 |        961 |                0.029 |         30 |
|     0.2 |       1004 |                0.173 |        214 |

Expert failures:

| cause                                                                    |   episodes |
|:-------------------------------------------------------------------------|-----------:|
| time ran out while still settling the cube onto its target (< 4 cm away) |         18 |
| cube left off target after a slip                                        |          3 |

Failure rate by injected noise level: 0.0: 0.0%, 0.1: 0.0%, 0.2: 2.1%

## with corrections (data_corr)

- 3000 episodes, 515956 steps; expert success 99.4% (18 failures).
- 1479 episodes contain a mid-task target move (placed: 509, transport: 504, reach: 466); expert success on them 99.7%.
- Share of steps by situation: reaching 36.7%, carrying 55.2%, done/waiting 8.1%.
- The gripper lets go of a cube 6730 times. **After 636 of those releases (9.45%) the cube still had to be moved again** — the situation a user's correction after placing creates.

Re-grasps (the expert lost or had to re-take a cube) by injected noise level:

|   noise |   episodes |   share_with_regrasp |   regrasps |
|--------:|-----------:|---------------------:|-----------:|
|     0   |       1035 |                0.159 |        165 |
|     0.1 |        961 |                0.203 |        201 |
|     0.2 |       1004 |                0.315 |        390 |

Expert failures:

| cause                                                                    |   episodes |
|:-------------------------------------------------------------------------|-----------:|
| time ran out while still settling the cube onto its target (< 4 cm away) |         13 |
| cube left off target after a slip                                        |          4 |
| time ran out while still carrying the cube                               |          1 |

Failure rate by injected noise level: 0.0: 0.0%, 0.1: 0.0%, 0.2: 1.8%

