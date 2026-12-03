"""
Trains the agent with MaskablePPO against three fixed bots (random, max power, heuristics), one worker each.
Continues from runs/<RUN_NAME>/vgc.zip if it exists. Each run trains up to TOTAL_TIMESTEPS more steps and exits,
or exits with DONE once TARGET_TIMESTEPS is reached. run.py starts it as python -m oracle.train.train.
"""


import sys
from functools import partial
from pathlib import Path

from poke_env import AccountConfiguration
from poke_env.environment import SingleAgentWrapper
from poke_env.player import RandomPlayer, MaxBasePowerPlayer, SimpleHeuristicsPlayer
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from oracle.config import FORMAT, STEPS_PER_ENV, TOTAL_TIMESTEPS, SAVE_EVERY, RUN_NAME, TARGET_TIMESTEPS, SEED, DONE
from oracle.env.actions import DoubleAgentWrapper
from oracle.env.targets import patch_targets
from oracle.env.teams import VGCTeams
from oracle.env.vgc import VGCEnv
from oracle.network.extractor import VGCExtractor
from oracle.train.checkpoint import PeriodicSave
from oracle.train.logger import BattleLogger
from oracle.train.stats import BattleStats

ROOT = Path(__file__).resolve().parents[2]
TEAM_DIR = ROOT / "data" / "teams"
RUN_DIR = ROOT / "runs" / RUN_NAME      # vgc.zip and battles.csv

PLAYERS = {
    RandomPlayer: "random",
    MaxBasePowerPlayer: "maxpower",
    SimpleHeuristicsPlayer: "heuristics",
}


def make_env(opponent_cls, seed):
    """
    Build one worker: our VGCEnv against one bot, wrapped for MaskablePPO and battle logging.

    :param opponent_cls: a poke-env player class from PLAYERS.
    :param seed: team shuffle seed for this worker.
    :return: the wrapped env.
    """

    patch_targets()     # each worker is its own process

    env = VGCEnv(
        battle_format=FORMAT,
        team=VGCTeams(TEAM_DIR, seed=seed),
        strict=False,
        choose_on_teampreview=True,
    )

    opponent = opponent_cls(
        battle_format=FORMAT,
        account_configuration=AccountConfiguration(f"opp-{PLAYERS[opponent_cls]}", None),
    )

    wrapped = DoubleAgentWrapper(SingleAgentWrapper(env, opponent))

    return Monitor(BattleStats(wrapped, env, PLAYERS[opponent_cls]))


def main():
    """
    Train one slice of up to TOTAL_TIMESTEPS steps, then save the model.
    """

    vec_env = SubprocVecEnv(
        [partial(make_env, cls, seed) for seed, cls in enumerate(PLAYERS)]
    )

    if (RUN_DIR / "vgc.zip").exists():
        # passing the extractor in keeps checkpoints loadable after the code moves
        model = MaskablePPO.load(
            RUN_DIR / "vgc",
            env=vec_env,
            custom_objects={"policy_kwargs": {"features_extractor_class": VGCExtractor}},
        )
        print(f"[loaded]    {RUN_DIR / 'vgc.zip'} at {model.num_timesteps} steps")
    else:
        model = MaskablePPO(
            "MultiInputPolicy",
            vec_env,
            n_steps=STEPS_PER_ENV,
            policy_kwargs={"features_extractor_class": VGCExtractor},
            seed=SEED,
            verbose=1,
        )

    print(f"[extractor] {type(model.policy.features_extractor).__name__}")

    try:
        # slice size
        slice_steps = TOTAL_TIMESTEPS
        if TARGET_TIMESTEPS is not None:        # None = train forever
            remaining = TARGET_TIMESTEPS - model.num_timesteps
            if remaining <= 0:
                print(f"[done]      {model.num_timesteps} steps, target reached")
                sys.exit(DONE)                  # finally still closes vec_env
            slice_steps = min(TOTAL_TIMESTEPS, remaining)

        # train
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        model.learn(
            total_timesteps=slice_steps,
            callback=CallbackList([
                BattleLogger(RUN_DIR / "battles.csv", expected=PLAYERS.values()),
                PeriodicSave(RUN_DIR / "vgc", SAVE_EVERY),
            ]),
            reset_num_timesteps=False,
        )

        # save
        model.save(RUN_DIR / "vgc")
        repairs = sum(vec_env.get_attr("n_repairs"))
        steps = sum(vec_env.get_attr("n_steps"))

        print(f"[saved]     {RUN_DIR / 'vgc.zip'}")
        print(f"[repairs]   {repairs} of {steps} steps ({repairs / max(steps, 1):.2%})")

    finally:
        vec_env.close()


if __name__ == "__main__":
    main()
