# AI-generated with Claude Code. Originally part of train.py, split out during the restructure.
#
# Prompt:
#   battles keep getting stuck when a trapped pokemon only has outrage or a move like that, poke-env
#   gives it no target so there is no legal action and the turn never moves. help me fix it without
#   editing poke-env itself


"""
Fix for poke-env's move targeting. train/train.py applies it in every worker.
"""


from poke_env.battle import DoubleBattle, Target
from poke_env.battle.move import SPECIAL_MOVES

_showdown_targets = DoubleBattle.get_possible_showdown_targets


def possible_targets(self, move, pokemon, dynamax=False):
    """
    Replacement for DoubleBattle.get_possible_showdown_targets.
    A trapped Pokémon whose only move is randomNormal (Outrage and the like) gets no target from poke-env,
    so no legal action exists and the battle stops advancing. Here it gets the opponent slots that still have a Pokémon.

    :param self: the DoubleBattle.
    :param move: the move to target.
    :param pokemon: the active Pokémon using it.
    :param dynamax: not used in gen 9, kept for poke-env's signature.
    :return: list of showdown target positions.
    """

    targets = _showdown_targets(self, move, pokemon, dynamax)

    if (targets != [self.EMPTY_TARGET_POSITION]
            or move.target != Target.RANDOM_NORMAL      # SELF moves also want no target
            or move.id in SPECIAL_MOVES):               # struggle is randomNormal but fine
        return targets

    pos = self.active_pokemon.index(pokemon)
    if not (self.trapped[pos] and [m.id for m in self.available_moves[pos]] == [move.id]):
        return targets

    return [slot for slot, foe in enumerate(self.opponent_active_pokemon, self.OPPONENT_1_POSITION) if foe is not None and not foe.fainted] or targets


def patch_targets():
    """
    Swaps possible_targets into DoubleBattle. Call it in every worker, since each worker is its own process.
    """

    DoubleBattle.get_possible_showdown_targets = possible_targets
