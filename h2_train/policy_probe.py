"""Read-only ZeroMQ ping for the operator dashboard's system Python process."""

import argparse
import json

import zmq


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    context = zmq.Context()
    socket = context.socket(zmq.REQ)
    socket.setsockopt(zmq.LINGER, 0)
    socket.setsockopt(zmq.RCVTIMEO, 600)
    socket.setsockopt(zmq.SNDTIMEO, 600)
    try:
        socket.connect(f"tcp://127.0.0.1:{args.port}")
        socket.send_json({"ping": True})
        print(json.dumps(socket.recv_json()), flush=True)
    finally:
        socket.close()
        context.term()


if __name__ == "__main__":
    main()
