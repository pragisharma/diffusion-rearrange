# Why does diffusion beat the MLP? Ablations and alternatives

Success rate. 'corrected' = experiment B (target moved 5/10/20 cm while reaching, carrying, or after placing; 360 episodes per cell). 'static' = the same scenes with no correction (40 per cell).

|                              |   params (M) |   corrected k=4 |   corrected k=8 |   corrected k=16 |   static k=4 |   static k=8 |   static k=16 |
|:-----------------------------|-------------:|----------------:|----------------:|-----------------:|-------------:|-------------:|--------------:|
| MLP (0.83M)                  |        0.835 |           0.983 |           0.872 |            0.5   |            1 |        0.975 |         0.725 |
| MLP, size-matched (1.14M)    |        1.136 |           0.994 |           0.842 |            0.628 |            1 |        0.925 |         0.875 |
| MLP, 4x larger (4.29M)       |        4.292 |           0.997 |           0.958 |            0.769 |            1 |        0.975 |         0.875 |
| U-Net, no diffusion (1.16M)  |        1.155 |           0.975 |           0.925 |            0.761 |            1 |        0.95  |         0.775 |
| Diffusion (1.16M)            |        1.155 |           0.992 |           0.994 |            0.906 |            1 |        1     |         0.925 |
| MLP + correction demos       |        0.835 |           0.994 |           0.667 |            0.669 |            1 |        0.825 |         0.75  |
| Diffusion + correction demos |        1.155 |           0.992 |           0.992 |            0.875 |            1 |        1     |         0.875 |
| MLP + DAgger round 1         |        0.835 |           0.994 |           0.964 |            0.936 |            1 |        1     |         1     |
| MLP + DAgger round 2         |        0.835 |           1     |           1     |            0.967 |            1 |        1     |         1     |
| MLP + DAgger round 3         |        0.835 |           1     |           0.997 |            0.961 |            1 |        1     |         0.975 |

Corrected, k = 16, by when the correction happened:

|                              |   placed |   reach |   transport |
|:-----------------------------|---------:|--------:|------------:|
| MLP (0.83M)                  |    0.242 |   0.692 |       0.567 |
| MLP, size-matched (1.14M)    |    0.45  |   0.817 |       0.617 |
| MLP, 4x larger (4.29M)       |    0.642 |   0.85  |       0.817 |
| U-Net, no diffusion (1.16M)  |    0.658 |   0.817 |       0.808 |
| Diffusion (1.16M)            |    0.825 |   0.967 |       0.925 |
| MLP + correction demos       |    0.583 |   0.758 |       0.667 |
| Diffusion + correction demos |    0.833 |   0.925 |       0.867 |
| MLP + DAgger round 1         |    0.875 |   0.967 |       0.967 |
| MLP + DAgger round 2         |    0.925 |   1     |       0.975 |
| MLP + DAgger round 3         |    0.9   |   0.992 |       0.992 |

