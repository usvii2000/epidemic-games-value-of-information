# Results: vaccination game and value of surveillance information

Run 2026-12-11 00:07, 96s on CPU.

**Fallbacks used:** none (both real datasets loaded).

Survey: Flu Shot Learning survey (24,119 complete respondents). Observed seasonal vaccination 0.477; doctor's recommendation 0.331.
Prior: WHO FluNet: 333 seasons from 80 countries. Effective R median 1.21; R without vaccination median 1.59, IQR 1.51-1.68; log-count noise SD 0.239.
Assumptions: {'D_INF': 3.0, 'EFF': 0.5, 'R_REF': 1.5892224381195965, 'LAMBDA': 1.0, 'PI_FLOOR': 0.01, 'COST_VACC': 0.1, 'COST_CAMPAIGN': 0.02}

## Survey odds ratios (95% bootstrap CI)

| feature | OR | 95% CI |
|---|---|---|
| opinion_seas_risk | 1.78 | 1.74-1.81 |
| opinion_seas_vacc_effective | 1.80 | 1.73-1.86 |
| opinion_seas_sick_from_vacc | 0.77 | 0.75-0.79 |
| age65 | 3.14 | 2.93-3.45 |
| doctor_recc_seasonal | 3.93 | 3.58-4.24 |

## Game at the median R (1.59)

- Equilibrium coverage, no campaign: 0.479; with a full campaign: 0.598; social optimum: 0.748.
- Attack rate at equilibrium: 0.248 without a campaign, 0.094 with a full campaign; at the social optimum: 0.000.
- Optimal campaign if R were known: 1.00 at the median R, 1.00 at the 90th-percentile R.

## Value of information (infection-equivalents per 1,000 people)

- Act now: campaign intensity 1.00, expected cost 170.49. EVPI: 0.00.

| weeks waited | value of information | cost of delay | net value of waiting |
|---|---|---|---|
| 0 | 0.00 | 0.00 | +0.00 |
| 2 | -0.00 | 6.40 | -6.40 |
| 3 | -0.00 | 12.35 | -12.35 |
| 4 | 0.00 | 21.15 | -21.15 |
| 5 | 0.00 | 33.27 | -33.27 |
| 6 | 0.00 | 48.30 | -48.30 |

Best waiting time: **0 weeks**.

## Leave-one-season-out

- 333 seasons. Mean realised cost per 1,000: act now 170.30, wait 170.30, oracle 170.30.
- Waiting lowered the cost in 0% of seasons and raised it in 0%. Waits chosen: {0: 333}.

## When does information matter? Campaign-cost sweep (per 1,000 people)

| campaign cost | campaign (act now) | EVPI | value of 2 weeks' info | cost of 2 weeks' delay | best wait | net value of best wait |
|---|---|---|---|---|---|---|
| 0.020 | 1.00 | 0.00 | -0.00 | 6.40 | 0 | +0.00 |
| 0.024 | 1.00 | 0.00 | -0.00 | 6.40 | 0 | +0.00 |
| 0.029 | 1.00 | 0.00 | -0.00 | 6.40 | 0 | +0.00 |
| 0.036 | 1.00 | 0.00 | -0.00 | 6.40 | 0 | +0.00 |
| 0.043 | 1.00 | 0.01 | -0.00 | 6.40 | 0 | +0.00 |
| 0.052 | 1.00 | 0.02 | 0.00 | 6.40 | 0 | +0.00 |
| 0.063 | 1.00 | 0.05 | 0.00 | 6.40 | 0 | +0.00 |
| 0.077 | 1.00 | 0.11 | 0.00 | 6.40 | 0 | +0.00 |
| 0.093 | 1.00 | 0.26 | 0.00 | 6.40 | 0 | +0.00 |
| 0.113 | 1.00 | 0.58 | 0.00 | 6.39 | 0 | +0.00 |
| 0.136 | 1.00 | 1.29 | 0.06 | 6.29 | 0 | +0.00 |
| 0.165 | 1.00 | 3.03 | 0.53 | 5.72 | 0 | +0.00 |
| 0.200 | 0.70 | 5.96 | 2.23 | 3.26 | 0 | +0.00 |
| 0.242 | 0.00 | 0.18 | 0.00 | 0.00 | 5 | +0.00 |
| 0.294 | 0.00 | -0.00 | -0.00 | -0.00 | 5 | +0.00 |
| 0.356 | 0.00 | -0.00 | -0.00 | -0.00 | 5 | +0.00 |
| 0.431 | 0.00 | -0.00 | -0.00 | -0.00 | 5 | +0.00 |
| 0.522 | 0.00 | -0.00 | -0.00 | -0.00 | 5 | +0.00 |
| 0.632 | 0.00 | -0.00 | -0.00 | -0.00 | 5 | +0.00 |
| 0.766 | 0.00 | -0.00 | -0.00 | -0.00 | 5 | +0.00 |
| 0.928 | 0.00 | -0.00 | -0.00 | -0.00 | 5 | +0.00 |
| 1.125 | 0.00 | -0.00 | -0.00 | -0.00 | 5 | +0.00 |
| 1.363 | 0.00 | -0.00 | -0.00 | -0.00 | 5 | +0.00 |
| 1.651 | 0.00 | -0.00 | -0.00 | -0.00 | 5 | +0.00 |
| 2.000 | 0.00 | -0.00 | -0.00 | -0.00 | 5 | +0.00 |

Most decision-relevant campaign cost: **0.2** (EVPI 5.96 per 1,000; best wait 0 weeks).
Leave-one-season-out at this cost (333 seasons): act now 288.93, wait 288.93, oracle 283.38 per 1,000; waiting lowered the cost in 0% of seasons and raised it in 0%. Waits chosen: {0: 333}.

## Sensitivity

| setting | eq. coverage | optimal coverage | campaign (act now) | EVPI | best wait | net value of best wait |
|---|---|---|---|---|---|---|
| base | 0.479 | 0.748 | 1.00 | 0.00 | 0 | +0.00 |
| vaccine cost 0.05 | 0.479 | 0.750 | 1.00 | 0.00 | 0 | +0.00 |
| vaccine cost 0.20 | 0.479 | 0.746 | 1.00 | 0.00 | 0 | +0.00 |
| risk response 0.5 | 0.480 | 0.748 | 1.00 | 0.00 | 0 | +0.00 |
| risk response 2 | 0.479 | 0.748 | 1.00 | 0.00 | 0 | +0.00 |
| efficacy 0.4 | 0.499 | 0.935 | 1.00 | 0.00 | 0 | +0.00 |
| efficacy 0.6 | 0.456 | 0.624 | 1.00 | 0.00 | 0 | +0.00 |
| campaign cost 0.05 | 0.479 | 0.748 | 1.00 | 0.01 | 0 | +0.00 |
