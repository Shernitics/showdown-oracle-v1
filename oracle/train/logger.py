# AI-generated with Claude Code. Originally part of metrics.py, split out during the restructure.
#
# Prompt:
#   help me write a callback that takes the battle stats from every env and writes one row per battle
#   into battles.csv. it should keep counting runs when I restart training and not break the file if I
#   change the columns. the csv gets really big when training for days so roll it over when it gets too
#   large. also warn me if one of the opponents stops giving battles because I can't tell when a worker dies


"""
Writes the rows from train/stats.py to battles.csv, one row per battle.
Also warns when an opponent stops producing battles. A stalled worker writes no rows, so otherwise it only shows up as a drifting win rate.
"""


import csv
import shutil
from collections import deque
from datetime import datetime
from pathlib import Path

from stable_baselines3.common.callbacks import BaseCallback

from oracle.train.helpers import free_name, last_run

# columns of battles.csv, the rows from train/stats.py must use the same keys
FIELDS = [
    "run", "steps", "opponent", "won", "turns", "reward", "tera",
    "mons", "mons_opp", "hp", "hp_opp", "r_switch", "r_move", "r_tera",
    "r_fix_pass", "r_fix_switch", "r_fix_move", "r_fix_tera",
    "r_friendly", "r_effective", "r_super", "r_no_effect", "tera_turn",
    "capped",
]

# battles.csv grows about 4.5MB an hour, so long runs roll it over
ROTATE_BYTES = 128 * 1024 * 1024
ROTATE_CHECK_EVERY = 500    # rows between size checks


class BattleLogger(BaseCallback):
    """
    Collects info["battle"] from every worker and appends one CSV row per battle.
    Each train.py run starts a new logger, and run numbers carry on from the existing log.
    """

    WINDOW = 600            # battles kept for the share check
    CHECK_EVERY = 200       # battles between checks

    def __init__(self, path, expected=()):
        """
        :param path: the battles.csv to write.
        :param expected: opponent names that should show up. Seeded so an opponent that never produces a battle is still caught.
        """

        super().__init__()
        self.path = Path(path)
        self.n_runs = 0
        self.n_capped = 0
        self.recent = deque(maxlen=self.WINDOW)
        self.seen_opponents = set(expected)
        self.since_check = 0
        self.since_size_check = 0
        self.write_failures = 0
        self.warned = set()

    def _on_step(self):

        for info in self.locals["infos"]:
            row = info.get("battle")
            if row is None:
                continue

            self.n_runs += 1
            row["run"] = self.n_runs
            row["steps"] = self.num_timesteps
            row["reward"] = info.get("episode", {}).get("r")

            if row.get("capped"):
                self.n_capped += 1
                print(f"[capped]    run {self.n_runs} vs {row['opponent']} truncated as hung "
                      f"({self.n_capped} so far)", flush=True)

            self._write(row)
            self.recent.append(row["opponent"])
            self.seen_opponents.add(row["opponent"])
            self.since_check += 1

            self.logger.record_mean("battle/won", float(bool(row["won"])))
            self.logger.record_mean("battle/turns", row["turns"])

        self._check_shares()
        return True

    def _check_shares(self):
        """
        Warn when an opponent falls below half its expected share of recent battles, and again when it recovers.
        """

        if self.since_check < self.CHECK_EVERY or len(self.recent) < self.WINDOW:
            return

        self.since_check = 0
        expected = len(self.recent) / max(len(self.seen_opponents), 1)

        for opponent in sorted(self.seen_opponents):
            count = sum(1 for o in self.recent if o == opponent)
            degraded = count < expected / 2

            if degraded and opponent not in self.warned:
                print(f"[DEGRADED]  {opponent}: {count} of last {len(self.recent)} battles "
                      f"(expected ~{expected:.0f}) at {self.num_timesteps} steps", flush=True)
                self.warned.add(opponent)
            elif not degraded and opponent in self.warned:
                print(f"[recovered] {opponent}: {count} of last {len(self.recent)} battles "
                      f"at {self.num_timesteps} steps", flush=True)
                self.warned.discard(opponent)

            self.logger.record(f"battle/share_{opponent}", count / max(len(self.recent), 1))

    def _on_training_start(self):
        """
        Keep the log if its header matches FIELDS. Otherwise copy the old file aside and start a new one.
        """

        if self.path.exists() and self.path.stat().st_size > 0:
            with self.path.open(newline="", encoding="utf-8") as f:
                header = next(csv.reader(f), None)

            if header == FIELDS:
                self.n_runs = self._resume_run()
                return

            # copy instead of rename: on Windows an open editor or indexer blocks renames, but not reads and writes
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            archived = free_name(self.path.with_name(f"{self.path.stem}-{stamp}{self.path.suffix}"))
            try:
                shutil.copyfile(self.path, archived)
                print(f"[archived]  {archived.name} (CSV schema changed)", flush=True)
            except OSError as exc:
                print(f"[warning]   could not archive old log ({type(exc).__name__}); "
                      f"it will be overwritten", flush=True)

        with self.path.open("w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()

    def _resume_run(self):
        """
        Where run numbering picks up. Checks the newest rolled file too, since the live log is nearly empty right after a rotation.

        :return: the last run number written so far.
        """

        # by modified time, since a same-second "-2" file would sort before the plain name
        archives = sorted(
            self.path.parent.glob(f"{self.path.stem}-*{self.path.suffix}"),
            key=lambda p: p.stat().st_mtime,
        )
        newest = last_run(archives[-1]) if archives else 0
        return max(last_run(self.path), newest)

    def _rotate(self):
        """
        Roll the log over once it passes ROTATE_BYTES. Copies then truncates, for the same reason as _on_training_start.
        """

        try:
            if self.path.stat().st_size < ROTATE_BYTES:
                return
        except OSError:
            return

        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        rolled = free_name(self.path.with_name(f"{self.path.stem}-{stamp}{self.path.suffix}"))

        try:
            shutil.copyfile(self.path, rolled)
            with self.path.open("w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=FIELDS).writeheader()
            print(f"[rotated]   {rolled.name} at {self.num_timesteps} steps", flush=True)
        except OSError as exc:
            print(f"[warning]   log rotation failed ({type(exc).__name__}); continuing", flush=True)

    def _write(self, row):

        # a lost row is survivable, a dead run is not
        try:
            with self.path.open("a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=FIELDS).writerow(row)
        except OSError as exc:
            self.write_failures += 1
            if self.write_failures in (1, 10, 100) or self.write_failures % 1000 == 0:
                print(f"[warning]   log write failed ({type(exc).__name__}), "
                      f"{self.write_failures} so far", flush=True)
            return

        self.since_size_check += 1
        if self.since_size_check >= ROTATE_CHECK_EVERY:
            self.since_size_check = 0
            self._rotate()
