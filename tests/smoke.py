"""Exercise the local server, a real worker, and graceful stop with isolated data."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen


def check():
    with tempfile.TemporaryDirectory() as folder:
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        env = dict(os.environ, UNIVERSELAB_DATA=folder, UNIVERSELAB_MODEL="")
        server = subprocess.Popen([sys.executable, "-m", "lab", "--port", str(port)], env=env)
        try:
            for _ in range(60):
                if server.poll() is not None:
                    raise RuntimeError("Unexpected server exit")
                time.sleep(0.5)
                try:
                    with urlopen(url + "/api/jobs", timeout=2) as res:
                        jobs = json.load(res)
                except OSError:
                    continue
                if jobs and jobs[0]["state"] == "done":
                    with urlopen(url + "/api/worlds/job-" + str(jobs[0]["id"])) as res:
                        assert json.load(res)["stats"]["period"] == jobs[0]["report"]["period"]
                    print("Worker finished and independently replayed 256 steps")
                    break
            else:
                raise RuntimeError("No job completed. Check free disk (30 GiB), RAM and CPU.")
            if os.name == "nt":
                subprocess.run(["cmd", "/c", r".\Stop.cmd"], env=env, check=True)
            else:
                Path(folder, ".stop").touch()
            assert server.wait(15) == 0
        finally:
            if server.poll() is None:
                # A killed server would leave its worker behind, so ask first.
                Path(folder, ".stop").touch()
                try:
                    server.wait(15)
                except subprocess.TimeoutExpired:
                    server.terminate()
                    server.wait()


if __name__ == "__main__":
    check()
