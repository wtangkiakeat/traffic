# Tuning log

Swept on training seeds [1, 2, 3] across balanced, heavy, side_road, uneven.
The held-out seeds 101 to 110 were not used here and were not looked at.
Every combination tried is listed, including the losers.

## actuated

| ACT_MAX_GAP | mean time loss (s) | mean worst-approach wait (s) |
| --- | --- | --- |
| 2.0 | 25.26 | 23.32 |
| 3.0 | 25.92 | 23.54 |
| 4.0 | 28.05 | 24.77 |
| 5.0 | 28.27 | 24.57 |

Chosen: `ACT_MAX_GAP=2.0`, the lowest mean time loss at 25.26 s.

## max_pressure

| MP_MARGIN | mean time loss (s) | mean worst-approach wait (s) |
| --- | --- | --- |
| 0 | 21.18 | 14.49 |
| 2 | 19.14 | 16.85 |
| 4 | 19.78 | 19.36 |

Chosen: `MP_MARGIN=2`, the lowest mean time loss at 19.14 s.

## Applying these

The runner reads each value from an environment variable, so the
held-out runs are reproduced with:

```powershell
$env:ACT_MAX_GAP = "2.0"
$env:MP_MARGIN = "2"
```

