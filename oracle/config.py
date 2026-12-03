"""
Settings for the Showdown server, reward and training. Change values here, not in env/, train/ or run.py.
"""


import os

# showdown
SHOWDOWN_DIR = os.environ.get("SHOWDOWN_DIR", "")  # full path to the cloned pokemon-showdown, set as an environment variable

# reward
VICTORY_VALUE = 1.0         # + win, - loss
FAINTED_VALUE = 0.3         # per pokemon fainted.
HP_VALUE = 0.1              # per full HP bar lost / dealt
STATUS_VALUE = 0.05         # per pokemon with status

# train
FORMAT = "gen9vgc2025regi"  # showdown format id
STEPS_PER_ENV = 512         # PPO n_step
TOTAL_TIMESTEPS = 84480     # steps per train.py run, not total.
SAVE_EVERY = 10240          # checkpoint to runs/<RUN_NAME>/vgc.zip every this many steps

# run
RUN_NAME = "run3"               # model and logs saved under runs/<RUN_NAME>/
TARGET_TIMESTEPS = 5_000_000    # training stops here
SEED = 0
DONE = 3                        # exit code from train.py once TARGET_TIMESTEPS is reached, read by run.py
