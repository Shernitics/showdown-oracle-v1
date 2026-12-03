"""
Trains until TARGET_TIMESTEPS (oracle/config.py), restarting the Showdown server every CYCLES slices.
"""


import socket
import subprocess
import sys
import time
from pathlib import Path

from oracle.config import SHOWDOWN_DIR, DONE

ROOT = Path(__file__).parent
SHOWDOWN = Path(SHOWDOWN_DIR)
TRAIN = [sys.executable, "-m", "oracle.train.train"]
CYCLES = 8
PORT = 8000
BOOT = 180  # max seconds to wait for the server to accept connections


def start_server():
    """
    Start the Showdown server in the background.

    :return: the server process.
    """

    print("[run] showdown starting", flush=True)
    return subprocess.Popen(
        ["node", "pokemon-showdown", "start", "--no-security"],
        cwd=SHOWDOWN,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )


def wait_for_server(proc):
    """
    Wait until the server accepts connections on PORT, or fail after BOOT seconds.

    :param proc: the server process from start_server.
    """

    deadline = time.time() + BOOT
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"showdown exited with code {proc.returncode}")
        try:
            socket.create_connection(("127.0.0.1", PORT), timeout=1).close()
            print("[run] showdown ready", flush=True)
            return
        except OSError:
            time.sleep(2)
    raise RuntimeError(f"showdown not ready after {BOOT}s")


def stop_server(proc):
    """
    Kill the server and everything it started.

    :param proc: the server process from start_server.
    """

    print("[run] showdown stopping", flush=True)
    subprocess.run(
        ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(3)


def main():

    if not SHOWDOWN_DIR or not (SHOWDOWN / "pokemon-showdown").exists():
        sys.exit("[run] set the SHOWDOWN_DIR environment variable to the full path of your pokemon-showdown folder")

    while True:
        server = start_server()
        try:
            wait_for_server(server)
            for _ in range(CYCLES):
                code = subprocess.run(TRAIN, cwd=ROOT).returncode
                if code == DONE:
                    return
                if code:
                    time.sleep(30)
                    break
        finally:
            stop_server(server)


if __name__ == "__main__":
    main()
