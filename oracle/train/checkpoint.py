# AI-generated with Claude Code. Originally part of train.py, split out during the restructure.
#
# Prompt:
#   help me save the model every few thousand steps while training. training crashed halfway through
#   saving once and vgc.zip got corrupted, so make sure that can't happen again


"""
Saves the model every few thousand steps during training.
"""


import os
from pathlib import Path

from stable_baselines3.common.callbacks import BaseCallback


class PeriodicSave(BaseCallback):
    """
    Saves the model every X steps.
    Saves to a .tmp.zip first and then renames it, so a crash mid save cannot corrupt vgc.zip.
    """

    def __init__(self, path, every):
        """
        :param path: where to save, without .zip.
        :param every: steps between saves (SAVE_EVERY in config.py).
        """

        super().__init__()
        self.path = Path(path)
        self.every = every
        self.last = 0

    def _on_step(self):

        if self.num_timesteps - self.last < self.every:
            return True

        self.last = self.num_timesteps
        self.path.parent.mkdir(parents=True, exist_ok=True)

        target = self.path.with_suffix(".zip")
        tmp = target.with_name(target.stem + ".tmp.zip")

        # a skipped save is survivable, a crash loop on a full disk is not
        try:
            self.model.save(tmp)
            os.replace(tmp, target)
        except OSError as exc:
            print(f"[warning]   checkpoint failed ({type(exc).__name__}), keeping the last one", flush=True)
            tmp.unlink(missing_ok=True)
            return True

        print(f"[checkpoint] {self.num_timesteps} steps", flush=True)
        return True
