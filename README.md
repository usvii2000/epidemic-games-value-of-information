# When is it worth waiting for data? A vaccination game and the value of surveillance information

A health authority must decide how hard to push seasonal influenza vaccination before it knows how fast the
season will grow. People then decide for themselves whether to vaccinate, and free-ride when others are
protected. Waiting for surveillance data reveals the growth rate, but the epidemic spreads in the meantime.

This project combines a **vaccination game**, calibrated on a real survey, with a **Bayesian
value-of-information analysis** built on real influenza seasons. It asks when information about the
reproduction number R is worth having, and whether it is worth waiting for.

![Value of information across campaign costs](results/figures/5_campaign_cost_sweep.png)

## Main results
All numbers come from one run on Kaggle (CPU, 96 seconds, seed 2026) using both real datasets, with no fallbacks.
The full report is [`results/RESULTS.md`](results/RESULTS.md).

**1. Behaviour from real data.** This is a logistic regression on 24,119 respondents to a US vaccination
survey, with 95% bootstrap confidence intervals.

| Factor | Odds ratio for seasonal vaccination |
|---|---|
| Doctor's recommendation | 3.93 (3.58-4.24) |
| Age 65+ | 3.14 (2.93-3.45) |
| Believes the vaccine is effective (per point, 1-5) | 1.80 (1.73-1.86) |
| Perceived risk of flu (per point, 1-5) | 1.78 (1.74-1.81) |
| Worried about getting sick from the vaccine (per point) | 0.77 (0.75-0.79) |

**2. Vaccination game** (at the median R = 1.59). Free-riding leaves equilibrium coverage at **48%**,
against a social optimum of **75%**. A full doctor-recommendation campaign raises coverage to **60%** and
cuts the attack rate from **25% to 9%**.

**3. Prior over R from real seasons.** Early growth rates were estimated for **333 influenza seasons in
80 countries** (WHO FluNet). The effective R has a median of 1.21; R without that season's vaccination has
a median of 1.59.

**4. Value of information** (in infection-equivalents per 1,000 people):
- Knowing R changes the best campaign only when a campaign costs about 0.1-0.24 infection-equivalents
  per person reached. At the peak of that range, the expected value of perfect information (EVPI) is **6.0**.
- Even there, waiting 2 weeks for surveillance gains **2.2** in information but costs **3.3** in delay,
  so acting at once is optimal.
- Leave-one-season-out on the 333 real seasons: the realised gap between "act now" and an oracle that
  knows R was **5.6**, close to the predicted 6.0.

| Free-riding gap | Value of information vs. cost of delay |
|---|---|
| ![](results/figures/2_game.png) | ![](results/figures/3_value_of_information.png) |

## Method
1. **Survey model.** A logistic regression of seasonal vaccination on perceived risk, vaccine attitudes,
   age 65+ and a doctor's recommendation (Flu Shot Learning data).
2. **Epidemic model.** SIR final size with a share p vaccinated (efficacy 0.5). An unvaccinated person's
   infection risk is 1 - exp(-R x), where x is the attack rate.
3. **Game.** Perceived risk follows actual risk. The **behavioural (logit / quantal-response)
   equilibrium** is the coverage at which the survey-estimated response to the remaining risk returns that
   same coverage. It is compared with the social optimum, which minimises vaccination cost plus infections.
4. **Authority.** It chooses the intensity of a recommendation campaign, anticipating the equilibrium
   response.
5. **Prior.** A weekly log-linear growth rate is fitted to the first 4 weeks of each FluNet season. It is
   converted to R with an SIR model, corrected for that season's vaccination, and smoothed with a kernel
   density estimate.
6. **Value of information.** The analysis computes EVPI and a preposterior analysis of waiting w = 2-6
   weeks, with a growth-rate estimate whose noise comes from the FluNet fits. Only the campaign's extra
   vaccinations are delayed.
7. **Checks.** A sweep over campaign costs, leave-one-season-out on the real seasons, and a sensitivity
   analysis for vaccine cost, efficacy and the risk-perception link.

## Run it
- **Kaggle (easiest).** Import `notebooks/epidemic_games_voi_kaggle.ipynb`. Under *Add Input*, add the two
  datasets below, then choose *Run All*. It runs on CPU in about 2 minutes.
- **Locally.** Put the datasets under `data/`, then run `pip install -r requirements.txt` and
  `python src/epidemic_games_voi.py`. Outputs go to `egvoi_run/`.

## Data
- **Flu Shot Learning** (US National 2009 H1N1 Flu Survey, via DrivenData):
  https://www.kaggle.com/datasets/soundslikedata/flu-shot-learning
- **Weekly Influenza Reports by Country** (WHO FluNet):
  https://www.kaggle.com/datasets/lachmann12/weekly-influenza-reports-by-country

## Limitations
- The infectious period (3 days), vaccine efficacy, costs and the risk-perception link are assumptions.
  Each is varied in the sensitivity table.
- The survey covers one US season (2009-10). FluNet counts depend on testing effort, so early growth of
  positive tests is only a proxy for epidemic growth.
- It uses deterministic SIR dynamics in one homogeneous population, without age structure or waning
  immunity.

## Repository layout
```
notebooks/   Kaggle notebook (the whole analysis)
src/         the same code as a Python script
results/     RESULTS.md, results.json, run log, per-season CSVs, figures
```

## Author
Usva Khan, M.S. Data Science. Licensed under the MIT License.
