# AI-generated with Claude Code. Originally part of metrics.py, split out during the restructure.
#
# Prompt:
#   the log rotation overwrites the old file when it rolls twice in the same second, help me make it pick
#   a name that is free. also the run numbers restart from 1 after rotating, read the last run number
#   from the end of the file instead


"""
Small shared utilities for the training log files.
"""


def free_name(path):
    """
    Find a file name that does not exist yet by adding -2, -3, ... to the stem.
    Timestamps collide when the log rolls twice inside one second, and copying onto an existing archive would destroy it.

    :param path: the preferred path.
    :return: path if it is free, otherwise the first free numbered version of it.
    """

    if not path.exists():
        return path

    for n in range(2, 10000):
        candidate = path.with_name(f"{path.stem}-{n}{path.suffix}")
        if not candidate.exists():
            return candidate

    return path


def last_run(path):
    """
    Read the highest run number in a battle log from the end of the file.
    Rotation moves rows out, so counting rows would restart the numbering every time the log rolls.

    :param path: a battles.csv log.
    :return: the last run number, or 0 if there is none.
    """

    try:
        size = path.stat().st_size
        with path.open("rb") as f:
            f.seek(max(0, size - 8192))
            tail = f.read().splitlines()
    except OSError:
        return 0

    for line in reversed(tail):
        first = line.split(b",", 1)[0].strip()
        if first.isdigit():
            return int(first)

    return 0
