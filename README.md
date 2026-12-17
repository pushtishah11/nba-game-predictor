# NBA Game Predictor 🏀

**[🔗 Live site: today's picks and track record](https://pushtishah11.github.io/nba-game-predictor/)** ·
**[📝 Write-up: what predicts an NBA game?](https://pushtishah11.github.io/nba-game-predictor/writeup.html)**

Predicts the winner of NBA games from team strength, recent form, rest, and **who's
actually playing**. It's trained on about 15,700 games from 2014-15 to today and tested
**walk-forward**: to score a season, the model trains only on the seasons before it.

**Result:** **66.5%** of games picked correctly on seasons the model never saw,
up from 56.0% for always picking the home team. Adding player availability was the
biggest single improvement (65.2% → 66.5%). The betting market is still better
(67.7% on the same games), and the [comparison](results/market.md) is included.
The model also predicts the winning margin, and the site tracks its live record
against Vegas.

![Accuracy by season](results/accuracy_by_season.png)

## Results

Walk-forward evaluation over 2017-18 through the current season (11,926 games):

| Model | Accuracy | Log loss | Brier |
|---|---|---|---|
| **Logistic regression** | **66.5%** | **0.6106** | **0.2115** |
| Gradient boosting | 66.2% | 0.6168 | 0.2139 |
| Logistic regression, no lineup features | 65.2% | 0.6231 | 0.2169 |
| Elo rating only | 64.5% | 0.6351 | 0.2218 |
| Always pick home team | 56.0% | 0.6865 | 0.2467 |
| *Betting market (11,916 of the same games)* | *67.7%* | *0.5991* | *0.2064* |

Lower is better for log loss and Brier score. Both measure whether the
*probabilities* are good, not just the picks. Per-season numbers are in
[`results/metrics.md`](results/metrics.md).

**Takeaways**
- **Elo does most of the work.** One rating per team, updated after every game,
  gets within two points of the full model.
- **Injuries are the biggest missing signal in score-only models.** When the home team
  is missing much more talent than usual it wins 49% of the time, yet a results-only
  model still expects about 60%. Lineup features fix most of that.
- **Rate players over a long window.** Averaging Game Score over a player's last 60
  games beat the last 20. Plus-minus, alone or added to Game Score, made things worse.
- **Back-to-backs matter.** Home teams win 56% when both teams are rested, 61% when
  the visitors are on a back-to-back, and 50% when the home team is.
- **Gradient boosting doesn't beat logistic regression** here. With about 16 mostly
  linear features there's little non-linear signal to find, so the simpler
  model wins and is easier to explain.
- **Home-court advantage has shrunk.** Home teams won 58.4% of games before 2019-20 and
  55.0% since 2020-21.
- **Vegas is still better.** When the model and the market disagree (about 1 game in 10),
  the market is right 56% of the time. Blending the two doesn't help, and betting on the
  model's edges would have lost 3-6%. Its predicted margins miss by 10.6 points on average,
  vs 10.3 for the spread. Lineups did close about half of the log-loss gap to the market.

More in the [write-up](https://pushtishah11.github.io/nba-game-predictor/writeup.html).

![When a team is missing players, results-only models miss it](docs/img/injuries.png)

<p float="left">
  <img src="results/calibration.png" width="40%" />
  <img src="results/feature_weights.png" width="55%" />
</p>

*Left: the probabilities are well calibrated. When the model says 75%, the home
team wins about 75% of the time. Right: the logistic regression's weights. Many
features overlap (Elo, win %, and margin all measure team strength), so don't
over-read single weights. For example, `home_games` and `away_games` cancel out,
so the model is really using the difference between them.*

## How it works

1. **Scrape** ([`src/scrape.py`](src/scrape.py), [`src/boxscores.py`](src/boxscores.py)):
   downloads every game's final score and the upcoming schedule from Basketball-Reference,
   and every player's box score from ESPN's public API. Both cache past seasons.
2. **Features** ([`src/features.py`](src/features.py)): for every game, using only
   games played *before* it:
   - **Elo ratings** with home-court advantage, a margin-of-victory multiplier, and
     regression toward the mean between seasons
   - Season win % and average point margin
   - Last-10-game win % and margin (recent form)
   - Days of rest and back-to-back flags
   - Neutral-site games (Paris, Mexico City, ...) and playoff flag
   - **Lineups** ([`src/availability.py`](src/availability.py)): each player is rated by
     his average Game Score over his last 60 games. A team's lineup value is the sum of
     its best 8 available players. The model sees the lineup gap between the teams and
     how each team's lineup compares with its usual one (last 10 games).

   For past games, "available" means the player actually played, which is slightly
   optimistic. For upcoming games, [`src/injuries.py`](src/injuries.py) uses ESPN's live
   rosters and injury report instead ("Out" = missing, "Day-To-Day" = 50%).
3. **Train** ([`src/train.py`](src/train.py)): walk-forward evaluation of the
   baselines and models above, then fits the final model on every completed game and
   saves its weights to [`models/model.json`](models/model.json). The predicted margin
   is the model's log-odds times a fitted points-per-unit scale, so it always agrees
   with the pick. [`src/retrain.py`](src/retrain.py) refits the weights about once a
   week during the season and keeps the old model if the new one looks wrong.
4. **Compare with Vegas** ([`src/odds.py`](src/odds.py), [`src/compare.py`](src/compare.py)):
   downloads every sportsbook's final pre-game moneyline from ESPN, converts it to a no-vig
   probability (median across books), and compares it with the model's walk-forward
   predictions, including a market + model blend, a betting simulation, and the
   point spread.
5. **Predict** ([`src/predict.py`](src/predict.py)): win probabilities for upcoming
   games.

## Quick start

```bash
git clone https://github.com/pushtishah11/nba-game-predictor.git
cd nba-game-predictor
pip install -r requirements.txt

python src/predict.py            # predictions for the next 3 days
```

Tests: `pip install -r requirements-dev.txt && python -m pytest`. They check, among
other things, that changing a game's result (or anything after it) never changes
its features, and that a pick is frozen once its game is over.

The repo includes the data and a trained model, so that works right away. To refresh
with the latest results and retrain:

```bash
python src/scrape.py      # ~1 min (past seasons are cached)
python src/boxscores.py   # first run ~25 min, then seconds
python src/features.py
python src/train.py
python src/odds.py        # betting lines, first run ~8 min
python src/compare.py     # model vs market -> results/market.md
python src/analysis.py    # charts for the write-up
```

Example output:

```
Model trained through 2026-12-15

Thu Dec 17, 2026
    Portland Trail Blazers @ Indiana Pacers            pick: Portland Trail Blazers by 1 (53%)
          Dallas Mavericks @ Philadelphia 76ers        pick: Philadelphia 76ers by 4 (62%)
             Atlanta Hawks @ Denver Nuggets            pick: Denver Nuggets by 3 (61%)
```

## Website

The [live site](https://pushtishah11.github.io/nba-game-predictor/) is a static page
([`docs/index.html`](docs/index.html)) hosted free on GitHub Pages. A GitHub Action
([`.github/workflows/update.yml`](.github/workflows/update.yml)) runs six times a day, because GitHub often starts scheduled jobs hours late and
picks should use game-day injury news. It:

1. scrapes the latest scores, schedule, box scores, and betting lines
2. retrains the model if it's more than a week old
3. runs [`src/export.py`](src/export.py), which pulls the injury report, predicts the next week
   of games, scores past picks, and writes `docs/data.json`
4. commits the update, which redeploys the site

A separate workflow runs the tests on every push.

Every prediction is also saved to `data/prediction_log.csv` before tip-off and frozen once the
game is over, so the site's **live track record** only counts picks made before tip-off.
The Results tab charts the running record against Vegas and checks whether 70% picks
really win about 70% of the time.

To preview the site locally:

```bash
python src/export.py
python -m http.server --directory docs 8000   # then open http://localhost:8000
```

## Project structure

```
├── data/
│   ├── raw/          # one CSV per season, straight from the scraper
│   │   └── box/      # player box scores, one gzipped CSV per season
│   ├── games.csv     # all games combined
│   └── features.csv  # model-ready features
├── models/model.json # the live model's weights
├── docs/             # the website (index.html, writeup.html, data.json, img/)
├── results/          # metrics and charts
├── src/              # scrape → features → train → predict / export
└── tests/
```

## Ideas for next steps

- Find what the market knows that the model doesn't (minutes limits? late news? matchups?)
- A lineup-adjusted player rating (RAPM) from play-by-play data; box-score plus-minus didn't help
- Use box-score stats like offensive/defensive rating instead of just points
- Predict game totals (combined points), not just the winner and margin

## Data

Game results are from [Basketball-Reference](https://www.basketball-reference.com/). Box scores,
rosters, injury reports, and betting lines are from ESPN's public site API.
This is a personal, educational project and is not affiliated with the NBA.
