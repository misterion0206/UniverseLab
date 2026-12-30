"""Run the local API and one isolated CPU worker. Ctrl+C shuts down both."""
import argparse
import asyncio
import multiprocessing as mp
import os
import socket
import threading
import webbrowser
from contextlib import asynccontextmanager

import uvicorn

from .api import DATA, app
from .store import connect, worker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--observer-only", action="store_true")
    args = parser.parse_args()
    host = "127.0.0.1"
    stop = mp.Event()
    flag = DATA / ".stop"

    async def monitor(proc):
        while not stop.is_set():
            if flag.exists() or not proc.is_alive():
                server.should_exit = True
                if not proc.is_alive():
                    print("Research worker exited unexpectedly", flush=True)
                return
            await asyncio.sleep(0.5)

    @asynccontextmanager
    async def lifespan(_app):
        proc = task = None
        if not args.observer_only:
            connect(DATA).close()
            flag.unlink(missing_ok=True)
            proc = mp.Process(target=worker, args=(DATA, stop), daemon=True)
            proc.start()
            task = asyncio.create_task(monitor(proc))
        if args.open:
            threading.Timer(1.0, webbrowser.open, args=(f"http://{host}:{args.port}/",)).start()
        try:
            yield
        finally:
            stop.set()
            if proc:
                task.cancel()
                proc.join(timeout=9)
                if proc.is_alive():
                    proc.terminate()
                    proc.join()
                flag.unlink(missing_ok=True)

    app.router.lifespan_context = lifespan
    with socket.socket() as sock:
        if os.name == "nt":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        sock.bind((host, args.port))
        server = uvicorn.Server(uvicorn.Config(app, host=host, port=args.port))
        server.run(sockets=[sock])


if __name__ == "__main__":
    mp.freeze_support()
    main()
