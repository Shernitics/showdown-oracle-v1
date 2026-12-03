# AI-generated with Claude Code. Originally part of metrics.py, split out during the restructure.
#
# Prompt:
#   help me add a gym wrapper that records stats for every battle, like if we won, turns, hp and mons left
#   for both sides, how often the agent switches, moves and teras and how often the action gets repaired.
#   also check if the moves are super effective or hitting my own pokemon. put it in info so i can log it.
#   sometimes battles get stuck and the worker hangs forever, if the turn doesn't move for a long time
#   cut the battle and print out the state so I can debug it


"""
Per-battle stats collected in each worker. On a battle's last step, BattleStats puts one row into info["battle"] for train/logger.py to write.
Also truncates battles that stop advancing, so a hung battle cannot block its worker forever.
"""


import sys
from datetime import datetime

import gymnasium as gym

from oracle.encode.battle import BROUGHT_SIZE

# the longest battle over 69k logged battles was 108 turns (~230 steps) and p99 was 21 turns
STALL_STEPS = 150           # steps without the turn moving before a battle counts as hung
MAX_EPISODE_STEPS = 500     # hard cap per battle


class BattleStats(gym.Wrapper):
    """
    Tracks one worker's battle and snapshots it on its last step into info["battle"].
    Goes outside DoubleAgentWrapper (it needs the repaired action) and inside Monitor.
    The row keys must match FIELDS in train/logger.py.
    """

    def __init__(self, env, vgc_env, opponent):
        """
        :param env: the DoubleAgentWrapper around this worker's VGCEnv.
        :param vgc_env: the VGCEnv itself, to read the live battle.
        :param opponent: opponent name for the log, e.g. "random".
        """

        super().__init__(env)
        self.vgc_env = vgc_env
        self.opponent = opponent
        self.n_capped = 0
        self._restart()

    def _restart(self):
        self.ep_steps = 0
        self.last_turn = None
        self.turn_stuck_for = 0
        self.tiers = [0, 0, 0, 0]                   # pass, switch, move, tera
        self.n_moves = 0                            # move/tera actions decoded
        self.n_attacks = 0                          # of those, damaging and aimed at a foe
        self.n_friendly = 0
        self.n_effective = 0
        self.n_super = 0
        self.n_no_effect = 0
        self.tera_turn = None
        self.repairs_before = list(self.env.repairs)

    def reset(self, **kwargs):
        out = self.env.reset(**kwargs)
        self._restart()
        return out

    def step(self, action):

        # read before the step, battle1 moves on during it. team preview actions are team slots, not moves
        battle = self.vgc_env.battle1
        counted = battle is not None and not battle.teampreview
        active = battle.active_pokemon if counted else None
        foes = battle.opponent_active_pokemon if counted else None
        turn = battle.turn if counted else None

        obs, reward, terminated, truncated, info = self.env.step(action)
        self.ep_steps += 1

        # action mix, using the repaired actions the battle actually saw
        if counted:
            for i, a in enumerate(self.env.last_action):
                tier = self.env.gimmick_tier(int(a))
                self.tiers[tier] += 1

                if tier == 3 and self.tera_turn is None:
                    self.tera_turn = turn

                if tier in (2, 3):
                    self._decode(int(a), i, active, foes)

        # hang check: steps piling up while the turn stands still
        now = self.vgc_env.battle1
        capped = False

        if not (terminated or truncated) and now is not None:
            if now.turn == self.last_turn:
                self.turn_stuck_for += 1
            else:
                self.last_turn = now.turn
                self.turn_stuck_for = 0

            if self.turn_stuck_for >= STALL_STEPS or self.ep_steps >= MAX_EPISODE_STEPS:
                self._report_hang(now)
                truncated = True
                capped = True
                self.n_capped += 1

        if terminated or truncated:
            info["battle"] = self._snapshot(self.vgc_env.battle1, capped)

        return obs, reward, terminated, truncated, info

    def _report_hang(self, battle):
        """
        Print enough state to diagnose a hung battle before it is truncated.
        Every read is guarded, so the report itself can never crash the worker.
        """

        def safe(fn, default="?"):
            try:
                return fn()
            except Exception:
                return default

        reason = "no turn progress" if self.turn_stuck_for >= STALL_STEPS else "step cap"

        print(
            f"\n[HANG] {datetime.now():%H:%M:%S} opponent={self.opponent} reason={reason}\n"
            f"       ep_steps={self.ep_steps} turn={safe(lambda: battle.turn)} "
            f"stuck_for={self.turn_stuck_for} teampreview={safe(lambda: battle.teampreview)}\n"
            f"       battle_tag={safe(lambda: battle.battle_tag)}\n"
            f"       last_action={safe(lambda: list(self.env.last_action))} "
            f"force_switch={safe(lambda: battle.force_switch)} "
            f"trapped={safe(lambda: list(battle.trapped))}\n"
            f"       active={safe(lambda: [getattr(m, 'species', None) for m in battle.active_pokemon])} "
            f"foes={safe(lambda: [getattr(m, 'species', None) for m in battle.opponent_active_pokemon])}\n"
            f"       avail_moves={safe(lambda: [[mv.id for mv in s] for s in battle.available_moves])}\n"
            f"       avail_switches={safe(lambda: [[p.species for p in s] for s in battle.available_switches])}\n",
            file=sys.stderr, flush=True,
        )

    def _decode(self, action, i, active, foes):
        """
        Read the move and target out of a move / tera action, mirroring poke-env's action layout,
        then count friendly fire and type effectiveness.

        :param action: one slot's action, 7-26 or 87-106.
        :param i: 0 = left slot, 1 = right slot.
        :param active: our active Pokémon before the step.
        :param foes: the opponent's active Pokémon before the step.
        """

        mon = active[i] if active and i < len(active) else None
        if mon is None:
            return

        moves = list(mon.moves.values())[:4]
        idx = (action - 7) % 20 // 5
        if idx >= len(moves):               # poke-env falls back to available_moves here
            return

        move = moves[idx]
        target = (action - 7) % 5 - 2       # -2, -1 own slots, 0 none, 1, 2 foes
        self.n_moves += 1

        if target == -(2 - i) and move.base_power > 0:
            self.n_friendly += 1

        if target not in (1, 2) or move.base_power == 0:
            return

        foe = foes[target - 1] if foes and target - 1 < len(foes) else None
        if foe is None:
            return

        multiplier = foe.damage_multiplier(move)    # reads tera type when terastallized
        self.n_attacks += 1
        self.n_effective += multiplier >= 1
        self.n_super += multiplier >= 2
        self.n_no_effect += multiplier == 0

    def _snapshot(self, battle, capped=False):
        """
        Summarize the finished battle as one log row.

        :param battle: the battle at its last step.
        :param capped: True if the battle was truncated as hung.
        :return: dict with the FIELDS keys, except run, steps and reward (BattleLogger adds those).
        """

        fixes = [a - b for a, b in zip(self.env.repairs, self.repairs_before)]
        steps = max(self.ep_steps, 1)
        mine = [m for m in battle.team.values() if m.selected_in_teampreview]
        seen = list(battle.opponent_team.values())
        unseen = BROUGHT_SIZE - len(seen)
        total = max(sum(self.tiers), 1)
        moves = max(self.n_moves, 1)
        attacks = max(self.n_attacks, 1)

        return {
            "opponent": self.opponent,
            "won": battle.won,
            "turns": battle.turn,
            "r_fix_pass": fixes[0] / steps,
            "r_fix_switch": fixes[1] / steps,
            "r_fix_move": fixes[2] / steps,
            "r_fix_tera": fixes[3] / steps,
            "tera": sum(m.is_terastallized for m in mine),
            "mons": sum(not m.fainted for m in mine),
            "mons_opp": BROUGHT_SIZE - sum(m.fainted for m in seen),
            "hp": sum(m.current_hp_fraction for m in mine) / max(len(mine), 1),
            "hp_opp": (sum(m.current_hp_fraction for m in seen) + unseen) / BROUGHT_SIZE,
            "r_switch": self.tiers[1] / total,
            "r_move": self.tiers[2] / total,
            "r_tera": self.tiers[3] / total,
            "r_friendly": self.n_friendly / moves,
            "r_effective": self.n_effective / attacks,
            "r_super": self.n_super / attacks,
            "r_no_effect": self.n_no_effect / attacks,
            "tera_turn": self.tera_turn,
            "capped": int(capped),
        }
