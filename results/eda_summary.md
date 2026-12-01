# Dataset summary

- episodes: 3000  |  control steps: 494816
- split: {'train': 2400, 'val': 300, 'test': 300}
- expert success rate: 0.993

|   n_objects |   episodes |   mean_steps |   success |   mean_final_err_mm |   passive_disturbance_mm |
|------------:|-----------:|-------------:|----------:|--------------------:|-------------------------:|
|           1 |       1000 |       70.92  |     0.989 |               4.424 |                    0     |
|           2 |       1000 |      149.476 |     0.997 |               5.955 |                    0.133 |
|           3 |       1000 |      241.685 |     0.993 |               7.791 |                    0.788 |

- corr(travel distance, steps) = 0.21;  corr(reach distance, steps) = 0.16
- episodes where non-active cubes moved > 5 mm in total: 0.8%
