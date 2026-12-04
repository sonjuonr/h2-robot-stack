"""Display the ACT control page while robot services are being prepared."""

import time

from act_web import start_web


class WaitingGate:
    def status(self):
        return {"phase": "waiting_fsm", "hold_reason": None, "record_dir": None,
                "ready": False, "running": False, "stopped": False}

    def request_prepare(self):
        return False

    def request_start(self):
        return False

    def latch(self, _reason):
        pass

    def request_park(self):
        return False


if __name__ == "__main__":
    server = start_web(WaitingGate())
    try:
        while True:
            time.sleep(1)
    finally:
        server.shutdown()
        server.server_close()
