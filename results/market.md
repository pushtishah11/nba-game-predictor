Walk-forward comparison with the betting market on 11,916 games (2017-18 to now). Market probability = median no-vig probability across sportsbooks' final pre-game moneylines.

| | Accuracy | Log loss | Brier |
|---|---|---|---|
| Betting market | 67.7% | 0.5991 | 0.2064 |
| My model | 66.5% | 0.6105 | 0.2114 |
| My model, no lineups | 65.2% | 0.6231 | 0.2169 |
| Elo only | 64.5% | 0.6351 | 0.2218 |

The model and the market pick different winners in 1,162 games (9.8%); the model is right in 44.5% of those.

**Market + model blend** (fit on earlier seasons, tested on the next):

| | Accuracy | Log loss | Brier |
|---|---|---|---|
| Market | 67.6% | 0.6001 | 0.2069 |
| Market + my model | 67.3% | 0.6003 | 0.2069 |

Average weight on the model: -15%.

**Betting simulation** (1 unit per bet at the median moneyline):

| Edge needed | Bets | Win rate | Profit (units) | ROI |
|---|---|---|---|---|
| 0% | 8,571 | 41.1% | -424.3 | -5.0% |
| 3% | 6,635 | 38.4% | -211.4 | -3.2% |
| 5% | 5,670 | 36.1% | -228.0 | -4.0% |
| 10% | 3,857 | 31.4% | -232.2 | -6.0% |

**Point spreads** (how far each predicted margin was from the final one):

| | Average miss (points) | Within 5 points |
|---|---|---|
| Betting market | 10.35 | 32.9% |
| My model | 10.55 | 30.6% |

**Against the spread** (break-even at the usual -110 price is 52.4%):

| Model differs by more than | Bets | Win rate |
|---|---|---|
| 0 points | 11,784 | 48.9% |
| 2 points | 4,276 | 49.3% |
| 4 points | 988 | 47.7% |
| 6 points | 193 | 47.7% |
