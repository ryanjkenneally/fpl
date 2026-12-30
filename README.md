# FPL Autopilot

A Fantasy Premier League manager that picks its own team. It chooses a squad for gameweek 1, then decides every transfer, line-up, captain and chip for the rest of the season, inside the FPL rules.

It also gives suggestions for your own FPL team: type in your squad, or load it with your team ID, and it works out transfers, captain, line-up and chips for the next gameweek.

It uses statistics and an exact solver only. There is no AI model and no AI service anywhere in it. It is written in Python, website included.

| Season | Autopilot | Average manager |
| --- | --- | --- |
| 2025/26, full replay | 2,138 | 1,895 |
| 2026/27, gameweeks 1 to 16 | 886 | 858 |

These are simulated teams scored with real results. Each decision could only see data from before its deadline. The settings were chosen on earlier seasons (2023/24 and 2024/25).

## Run it

You need Python 3.10 or newer.

```
git clone https://github.com/ryanjkenneally/fpl.git
cd fpl
pip install -r requirements.txt
python run.py
```

Your browser opens at <http://localhost:5050>. The first run downloads the data and takes a minute or two.

To run a season in the terminal instead:

```
python run.py --simulate 2025-26
```

## What it shows

- **Autopilot**: its own squad for the next gameweek, with transfers, captain and chip
- **My team**: suggestions for your squad
- **Season**: every decision and score, finished or projected
- **Players**: expected points for every player
- **How it works**: the method in plain words

## Suggestions for your own team

Open **My team**. There are two ways to enter a squad:

- **Load it from FPL.** Give your team ID, which is the number after `entry/` in the address of your Points page. No password is needed. It reads your squad, bank, selling prices, free transfers and chips as they were at the last deadline. FPL keeps newer transfers private, so add those by hand.
- **Type it in.** Fill in 15 players, your free transfers, bank and remaining chips.

You can also mark players you will not sell, and set how many extra transfers you would pay 4 points for. The page then shows:

- the best plan for each number of transfers, and which one comes out ahead
- the best single transfers
- the starting eleven, bench order and captain
- whether to play a chip
- each player's chance of starting, expected points and injury news

Your team is saved in `results/my_team.json` on your computer. That folder is not part of the repository.

## How it decides

1. Team attack and defence ratings from goals and expected goals (a weighted Poisson fit)
2. Each player's chance of starting and rates per 90 minutes, with recent matches counting more and small samples pulled towards the norm for their position and price
3. Expected points from the FPL scoring rules
4. Integer programming (SciPy's HiGHS solver) finds the legal squad with the most expected points over six gameweeks

| File | Job |
| --- | --- |
| `fpl/rules.py` | the FPL rules and scoring |
| `fpl/data.py` | downloading and tidying the data |
| `fpl/forecast.py` | expected points |
| `fpl/optimiser.py` | choosing squads and line-ups |
| `fpl/simulator.py` | playing the season, chips and scoring |
| `fpl/myteam.py` | reading and checking your own team |
| `fpl/advice.py` | suggestions for your own team |
| `fpl/web.py`, `fpl/charts.py` | the website |

## Good to know

- Picks for the live season are saved in `results/`. Once a deadline passes, the pick you were shown is the one that gets scored.
- Replays use the final fixture list, so rearranged matches are known a little early. They have no old injury news, so an injury is only noticed after a missed match.
- Gameweeks that have not been played are scored with expected points and labelled as projections. They tend to be a little optimistic.
- One simulated season involves a lot of luck. Small changes to the input data moved the 2026/27 score by 70 points, because one different transfer changes every later week.
- It does not log in to FPL or change your real team.

## Tests

```
pip install pytest
pytest
```

## Data

Live data comes from the official FPL API, with [FPL Core Insights](https://github.com/olbauday/FPL-Core-Insights) as a backup. Past seasons come from [vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League). This project is not connected to the Premier League.
