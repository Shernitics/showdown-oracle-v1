# Showdown Oracle V1

> A reinforcement learning agent that plays competitive VGC doubles (Gen 9, Reg I) on a local Pokémon Showdown server.

## Status
Training works and results are below. They come from the training battles.

## How it works
- The agent trains against three scripted bots from poke-env: `RandomPlayer`, `MaxBasePowerPlayer` and `SimpleHeuristicsPlayer`, one worker each.
- Every turn the battle is encoded into numbers: 12 Pokémon slots (own and opponent), 4 moves per Pokémon and field state like weather and field conditions.
- A PyTorch network trained with MaskablePPO (sb3-contrib) picks one action per active Pokémon. Illegal actions are masked out, and pairs of actions that are only illegal together (both Pokémon switching to the same teammate, both terastallizing) are fixed in `oracle/env/actions.py`.
- Teams come from a pool of 582 Regulation I teams, so the agent can't just learn one matchup.

## Results
All results come from one 23.5M step training run. The agent was still sampling its actions during these battles, hence these are training numbers and not its best case. Graphs by Brandon Wong.

![Learning curve: win rate vs training steps](docs/learning_curve.png)

| Opponent               | First 500 battles | Last 500 battles | Last 3M steps |
|------------------------|-------------------|------------------|---------------|
| RandomPlayer           | 51%               | 95%              | ~92%          |
| MaxBasePowerPlayer     | 5%                | 55%              | ~54%          |
| SimpleHeuristicsPlayer | 3%                | 46%              | ~44%          |

![Before vs after training: win rate per opponent](docs/before_after.png)

Beating `RandomPlayer` mostly shows the agent works. Against the two stronger opponents the final agent is roughly evenly matched, not clearly ahead.

### Findings
- **It learned fast and then levelled off.** Almost all of the improvement happened within the first 0.15M steps. Against `RandomPlayer` the win rate jumped from about 73% to over 90%, and against the other two it climbed from about 18% and 12% to roughly 50% and 40%. After that the lines stay flat.
- **It did not clearly learn type matchups.** Super effective attacks stayed around 15-18% and attacks with no effect around 6% for all 23.5M steps. Only a small drop in no-effect attacks against `RandomPlayer` (about 6.2% to 5.5%) hints at improvement.
- **It uses Tera in most battles.** By 1M steps it used Tera in about 97-98% of battles, almost always on turn 1. Later this fell to about 84-89%, and it waited longer before using it (about turn 1.5 to 1.9). This could mean it became more selective.
- **It still hits its own partner sometimes.** Friendly fire was 2-4% of attacks early on and fell under 1.5% around 1M steps. However, it crept back up to about 1% against `RandomPlayer` and 2-2.7% against the other two, hence the agent reduced it but never fully stopped.
- **Battle length barely changed.** Battles last about 6.5 turns against `RandomPlayer` and 5.5 against the other two, apart from a small early drop (about 7.5 to 6.3 turns against `RandomPlayer`).

<details>
<summary>More graphs</summary>

The first 2M steps with finer bins, where almost all of the learning happens.

![Learning curve, first 2M training steps](docs/learning_curve_first_2m.png)

Super effective and no-effect attacks with the y-axis starting at 0. The zoomed version makes the wiggles look larger than they really are.

![Type effectiveness over training](docs/type_effectiveness.webp)

![Type effectiveness over training, zoomed](docs/type_effectiveness_zoomed.webp)

How often and when the agent terastallizes.

![Terastallization over training](docs/terastallization.webp)

Attacks that hit the agent's own partner.

![Friendly fire over training](docs/friendly_fire.png)

Average turns per battle.

![Battle length over training](docs/battle_length.png)

</details>

## Limitations
- The agent is tested against the same three bots it trains against, and on the same team pool.
- Scripted bots are not human players. These numbers say nothing about ladder play.
- Reward weights in `oracle/config.py` were picked by hand, not tuned.
- The two active Pokémon pick their actions independently, so the agent can't coordinate them well.
- The observation gives move types and Pokémon types separately, so the agent has to learn how they interact by itself. It did not clearly learn this (see Findings).
- Windows only (`run.py` uses `taskkill`).

Besides that, some teams cause problems in poke-env, so they were handled as follows:
- **Dondozo + Tatsugiri (Commander):** when Tatsugiri uses Commander, it occupies its slot but can neither act nor switch. `MaxBasePowerPlayer` orders a switch anyway, Showdown rejects it and the turn never advances. Hence the 9 teams with this pair were removed.
- **Zacian:** poke-env keeps only the first 4 moves, but a Crowned Zacian or Zamazenta with Iron Head ends up tracking 5, so the real move falls off. The 78 teams with this set were removed. Since Behemoth Blade is effectively mandatory on Zacian, this removes every Zacian team from the pool.
- **Ditto:** Ditto teams are still in the pool and cause occasional hangs. If the foe has not revealed any moves yet, Ditto ends up with an empty moveset, and paired with a forced switch no legal action exists. `oracle/train/stats.py` cuts these battles off so the worker can carry on.

## Setup
Needs Python 3.12 and Node.js.

1. Clone the Showdown server anywhere and check out the version used for this project:
   ```
   git clone https://github.com/smogon/pokemon-showdown.git
   cd pokemon-showdown
   git checkout 00c061991c64240ffc939f1e450316182f8764f6
   npm install
   cp config/config-example.js config/config.js
   ```
2. Set the `SHOWDOWN_DIR` environment variable to the full path of that folder, then open a new terminal:
   ```
   setx SHOWDOWN_DIR "C:\path\to\pokemon-showdown"
   ```
3. Install Python packages (GPU users: install torch first, see `requirements.txt`):
   ```
   pip install -r requirements.txt
   ```

## Training
Settings are in `oracle/config.py`. Before a new run, set:
- `RUN_NAME`: the model and battle log are saved to `runs/<RUN_NAME>/`.
  A new name starts from scratch, and an existing name continues that run.
- `TARGET_TIMESTEPS`: training stops at this many steps. `None` trains forever.
  The default is 5M, however the results above used about 23.5M steps, so set it higher to reproduce them.

Then run:
```
python run.py
```
This starts the Showdown server and runs `oracle/train/train.py` in slices of `TOTAL_TIMESTEPS` steps, restarting the server every 8 slices, until the target is reached.

Battle results go to `runs/<RUN_NAME>/battles.csv`. Split win rates by opponent instead of using the overall average.

## Project layout
The code follows the pipeline: **encode → env → network → train**.
```
run.py                  runs training in slices and restarts the server
oracle/
    config.py           showdown path, reward weights and training settings
    encode/             battle state -> numbers
        pokemon.py      one Pokémon
        moves.py        one move
        battle.py       field and side state
        state.py        the full observation for one turn
        vocab.py        ids and caps shared by the encoders
        helpers.py      normalize
    env/                the game as a gym environment
        vgc.py          observation space, actions -> orders, reward
        actions.py      splits out the action mask, repairs jointly illegal actions
        targets.py      fix for poke-env move targeting
        teams.py        team pool
    network/
        extractor.py    observation -> features for the policy
    train/
        train.py        MaskablePPO training
        checkpoint.py   periodic saves
        stats.py        per-battle stats and hang detection
        logger.py       writes battles.csv
        helpers.py      log file utilities
data/teams/             582 team pastes + MANIFEST.csv
runs/<RUN_NAME>/        model and battle log (not in git)
```

## Tech
Python · PyTorch · Stable-Baselines3 / sb3-contrib · poke-env · Pokémon Showdown

## Credits
- **Teams:** the 582 teams in `data/teams/` were built by real players and collected by
  [VGCPastes](https://x.com/VGCPastes). `data/teams/MANIFEST.csv` lists each team's
  player, event, placement, date and original pokepaste. The pastes were converted to
  Showdown's export format with nicknames removed. These teams belong to their creators
  and are not covered by this repository's license.
- **Graphs:** Brandon Wong.
- **[Pokémon Showdown](https://github.com/smogon/pokemon-showdown)** (MIT): battle simulator.
- **[poke-env](https://github.com/hsahovic/poke-env)** (MIT): Python interface to Showdown.
- **[Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) / sb3-contrib** (MIT): MaskablePPO.

Pokémon is a trademark of Nintendo, Game Freak and Creatures. This project is not affiliated with them.

## License
The code is MIT licensed, see [LICENSE.md](LICENSE.md). The team data is not, see Credits.
