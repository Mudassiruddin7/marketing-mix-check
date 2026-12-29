# marketing-mix-check

I had not built a marketing mix model before, so I built a small one on Meta's open Robyn sample data, then gave it revenue I had made myself, where I already knew the answer. The model fits the real data well. Its standard confidence intervals do not hold up.

## The model

Weekly revenue for 208 weeks, explained by spend on five channels (TV, OOH, print, Facebook, search) plus competitor sales, a newsletter, events, yearly seasonality and a trend. Each channel gets a geometric adstock (carry-over) and a Hill saturation curve. The coefficients come from ridge regression, with media kept non-negative. Adstock decay, saturation point, curve shape and the ridge penalty are chosen by rolling-origin cross-validation on the first 156 weeks. The last 52 weeks are held out.

On those 52 held-out weeks the model is off by 11.3% on average (MAPE), with R² 0.870.

![fit](fig_fit.png)

| Channel | ROI | 90% interval, hyperparameters fixed | 90% interval, search repeated |
|---|---|---|---|
| TV | 10.65 | 7.46 to 14.62 | 5.87 to 14.11 |
| OOH | 2.06 | 0.80 to 3.47 | 0.08 to 3.65 |
| Print | 15.02 | 0.00 to 37.67 | 0.00 to 30.21 |
| Facebook | 21.14 | 2.67 to 48.78 | 0.00 to 88.82 |
| Search | 17.93 | 5.15 to 28.56 | 0.00 to 57.04 |

ROI is revenue per unit of spend over the 208 weeks. Both intervals come from a block bootstrap of the residuals (13-week blocks). The first refits the coefficients with the chosen adstock and saturation held fixed, which is the usual shortcut. The second repeats the whole hyperparameter search on every resample.

## The known-answer test

I kept the real spend and replaced revenue with a series built from adstock, saturation and ROI values I chose, close to the real-data estimates: TV 10, OOH 2, Facebook 20, search 18. Print got no effect at all. I added noise the size of the real residuals and ran the same pipeline on 20 noise draws.

![recovery](fig_recovery.png)

| Channel | True ROI | Mean recovered | Covered by fixed interval | Covered by repeated-search interval |
|---|---|---|---|---|
| TV | 10 | 10.1 | 11 of 20 | 19 of 20 |
| OOH | 2 | 2.4 | 12 of 20 | 19 of 20 |
| Print | 0 | 6.2 | 15 of 20 | 17 of 20 |
| Facebook | 20 | 29.2 | 13 of 20 | 18 of 20 |
| Search | 18 | 19.3 | 19 of 20 | 20 of 20 |

A 90% interval should contain the true value in about 18 of 20 draws. With the hyperparameters held fixed, TV managed 11. Repeating the search brings every channel to 17 or more, but the intervals get 1.3 to 1.8 times wider.

Print, which does nothing, came out with an interval above zero in 5 of 20 draws, and 3 of 20 even with the repeated search. Its recovered ROI went as high as 32.9. So I would not read the real-data print ROI of 15.02 as an effect. Facebook, the smallest budget at 0.45M over four years, came back anywhere between 0 and 76.4 against a true 20. The exact adstock decay was found in 1 of 20 draws for TV and 0 of 20 for Facebook, so the decay estimates on their own say little.

## Limits

- The data is simulated, and my synthetic revenue uses the same adstock and Hill forms as the model. That is the easy case. A real channel that behaves differently would do worse.
- Spend only. Robyn's sample also has Facebook impressions and search clicks, which I did not use.
- Ridge with a grid search, not a Bayesian model and not Robyn itself.
- The noise is independent week to week. Real residuals usually are not.

What I would test next is how much one lift test on a single channel, fed in as a prior, narrows the intervals for the other four.

## Run it

```
pip install numpy pandas matplotlib
python mmm.py
```

It writes `results.json` and both figures. The repeated-search bootstrap is the slow part, a few minutes on a laptop CPU.

The data is `dt_simulated_weekly` from [Robyn](https://github.com/facebookexperimental/Robyn) (MIT licence, Copyright (c) Meta Platforms, Inc. and its affiliates). It is simulated, not real company data.
