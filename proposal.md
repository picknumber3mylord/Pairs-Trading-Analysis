# Research Proposal

**Research Question:** Does applying a cointegration filter identify pairs with more reliable subsequent convergence, and does incorporating estimated mean-reversion speed into pair selection and holding-period limits further improve out-of-sample, after-cost, risk-adjusted performance?

**Hypothesis:**

- **H1:** We hypothesize that cointegration filtering identifies pairs with more reliable convergence and higher after-cost profitability; this would be weakened if accepted pairs perform no better than rejected pairs or improvements reflect reduced trading activity or risk exposure.
- **H2:** We hypothesize that mean-reversion-speed filters and holding-period limits improve after-cost risk-adjusted performance; this would be weakened if they fail to predict better convergence outcomes or deliver incremental economic value after costs and risk adjustments.

**Rationale:** Although cointegration filtering identifies historically stable, mean-reverting relationships in past studies, it does not establish how quickly deviations converge or whether convergence is economically profitable. Improved strategy performance may also reflect reduced trading activity or risk exposure rather than superior pair selection. Since slow or failed convergence can generate losses and prolonged holding costs, we investigate whether estimated mean-reversion speed can improve pair selection and lead to more effective holding-period limits.

**Scope:** We use CRSP daily U.S. equity data (2009–2023) via Columbia's WRDS subscription, covering 3000 historic liquid common stocks, including adjusted prices, returns, volumes, identifiers, and delisting information. Strategy development covers 2010–2018, with out-of-sample evaluation from 2019–2023.

**Baseline:** We first implement Gatev et al.'s (2006) minimum-distance pairs-trading framework, which selects pairs by historical price similarity and trades deviations using predefined entry and exit rules. We then apply a cointegration selection filter, drawing on Rad et al. (2016), to establish our primary research baseline. Our proposed modification incorporates estimated mean-reversion half-life to (1) filter pairs based on historical convergence speed and (2) impose pair-specific maximum holding periods on trades that fail to converge. These modifications appear in prior work as fixed design choices (Avellaneda and Lee, 2010; Clegg and Krauss, 2018; Chan, 2013), but their isolated effect on convergence and after-cost value has not, to our knowledge, been measured.

**Test Plan:** We will use rolling 12-month formation and six-month trading windows, with parameters calibrated during 2010–2018 and frozen for out-of-sample evaluation in 2019–2023. Pairs will be identified during the formation period. We will compare 5 specifications: distance baseline, cointegration filter, cointegration plus half-life filter, cointegration plus time stop, and all three modifications combined. We will analyze convergence rates, holding periods, failed-trade losses, net returns, and trading activity and risk exposure (trade counts, capital deployed, return volatility), including outcomes for rejected pairs and early exits. We report return per trade and return on committed capital alongside Sharpe ratios. We will account for transaction and short-borrowing costs when evaluating strategy profitability and risk-adjusted performance. Entry, exit, sizing and cost rules are identical across all specifications.

**Division of Work:**

- Nathan Shang: Data preparation, reviewed by Darshan Purushan.
- Darshan Purushan: Baseline strategy implementation, reviewed by David Li.
- David Li: Parameter validation, reviewed by Murong Ning.
- Murong Ning: Out-of-sample testing, reviewed by Chloe Ke.
- Chloe Ke: Robustness analysis, reviewed by Nathan Shang.
