"""Verify the service transcript and its correspondence to the local action log."""

import csv
import hashlib
import json
import math
from pathlib import Path
import struct

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, utils

PUBLIC = bytes.fromhex(
    "041515593736cb571b4ac137258ade6d64561675cf38681b4c6f23fd19e8d80131"
    "239379318b9ccaa869b06816f0dd04e97cb42d9e20b2cdab77daaeec45749712"
)
DOMAIN = b"SenSa/live/receipt/1\0"
PROTOCOL = Path(__file__).with_name("protocol.json").read_bytes().replace(b"\r\n", b"\n")
SPEC = json.loads(PROTOCOL)
PIN = bytes.fromhex(SPEC["controller_commitment"])
WIDTH = {"ant": 8, "cube": 5, "pusht": 2, "fourroom": 2, "wall": 5}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def magic(kind):
    if kind == "wall":
        base = hashlib.sha256(b"SenSa/PreplayWM/Cube-Invisible/1").digest()
        return hashlib.sha256(base + b"/signed/2").digest()
    base = hashlib.sha256(PROTOCOL + b"/interactive/1/" + kind.encode()).digest()
    return hashlib.sha256(base + b"/seed-stream/2").digest()


def authenticate(request, inputs, replies, signature):
    check(len(inputs) == 32 and len(signature) == 64, "Invalid receipt")
    key = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), PUBLIC)
    der = utils.encode_dss_signature(
        int.from_bytes(signature[:32], "big"), int.from_bytes(signature[32:], "big")
    )
    message = DOMAIN + request + PIN + inputs + hashlib.sha256(replies).digest()
    key.verify(der, message, ec.ECDSA(hashes.SHA256()))


class Transcript:
    def __init__(self, sock, request):
        self.socket = sock
        self.request = request
        self.inputs = hashlib.sha256()
        self.replies = bytearray()

    def sendall(self, data):
        self.socket.sendall(data)
        self.inputs.update(data)

    def recv_into(self, view):
        n = self.socket.recv_into(view)
        self.replies.extend(view[:n])
        return n

    def complete(self, read, directory):
        end = read(self.socket, 65)
        check(end[:1] == b"Z", "Incomplete session")
        signature = end[1:]
        authenticate(self.request, self.inputs.digest(), self.replies, signature)
        if directory is not None:
            record = dict(request=self.request.hex(), controller=PIN.hex(),
                          input_sha256=self.inputs.hexdigest(), signature=signature.hex())
            with (directory / "responses.bin").open("xb") as file:
                file.write(self.replies)
            with (directory / "service.json").open("x", encoding="utf-8") as file:
                json.dump(record, file, indent=2)


def load(folder, name, maximum):
    path = folder / name
    check(not path.is_symlink() and path.stat().st_size <= maximum, name)
    return path.read_bytes()


def verify_service(folder):
    record = json.loads(load(folder, "service.json", 8192))
    request = bytes.fromhex(record["request"])
    replies = load(folder, "responses.bin", 4_000_000)
    check(record["controller"] == PIN.hex(), "Controller digest changed")
    authenticate(request, bytes.fromhex(record["input_sha256"]), replies,
                 bytes.fromhex(record["signature"]))
    experiment = json.loads(load(folder, "experiment.json", 300_000))
    wall = "suite" in SPEC
    if wall:
        kind, pairs, nonce = "wall", experiment["panel"], experiment["session_nonce"]
        seeds = b""
    else:
        panel = json.loads(load(folder, "panel.json", 100_000))
        kind, pairs, nonce = panel["environment"], panel["pairs"], panel["nonce"]
        check(kind in SPEC["rules"] and experiment["environment"] == kind, "Environment")
        check(panel["declared_controller"] == PIN.hex(), "Controller mismatch")
        if not panel["independent_seeds"]:
            check(panel["planner_seeds"] == [s + i for s, i in pairs], "Seed mismatch")
        seeds = struct.pack(f"!{len(pairs)}Q", *panel["planner_seeds"])
    check(1 <= len(pairs) <= 150 and len(nonce) == 64, "Invalid session")
    for a, b in pairs:
        check(type(a) is int and type(b) is int, "Invalid episode identifiers")
        check((0 <= a < 50 and 1 <= b <= 3) if wall
              else (42 <= a <= 44 and 0 <= b < 50), "Episode out of range")
    check(len(set(map(tuple, pairs))) == len(pairs), "Duplicate episode")
    expected = magic(kind) + bytes.fromhex(nonce) + bytes([len(pairs)]) + seeds
    check(request == expected, "Request differs from signed session")
    width = WIDTH[kind]
    fields = ("task", "repeat") if wall else ("seed", "task")
    episodes = csv.DictReader(load(folder, "episodes.csv", 200_000).decode().splitlines())
    offset = 0
    check((folder / "actions.csv").stat().st_size <= 32_000_000, "Action file size")
    with (folder / "actions.csv").open(newline="", encoding="utf-8") as stream:
        actions = csv.DictReader(stream)
        for pair in pairs:
            row = next(episodes, None)
            check(row and [int(row[k]) for k in fields] == pair, "Episode order")
            n = int(row["actions" if wall else "budget"])
            check((1 <= n <= 140) if wall else n == SPEC["rules"][kind]["steps"], "Steps")
            for step in range(1, n + 1):
                line = next(actions, None)
                check(line and [int(line[k]) for k in fields] == pair
                      and int(line["step"]) == step, "Action order")
                vector = struct.unpack_from(f"<{width}d", replies, offset)
                offset += 8 * width
                ns, = struct.unpack_from("!Q", replies, offset)
                offset += 8
                if not wall:
                    vector = struct.unpack(f"<{width}f", struct.pack(f"<{width}f", *vector))
                check(all(float(line[f"action_{i}"]) == v for i, v in enumerate(vector)),
                      "Action differs from the signed response")
                check(math.isclose(float(line["controller_ms"]), ns / 1e6,
                                   rel_tol=1e-14, abs_tol=1e-10), "Controller time")
            check(replies[offset:offset+1] == b"K", "Episode boundary")
            offset += 1
        check(offset == len(replies) and next(actions, None) is None
              and next(episodes, None) is None, "Unexpected extra data")
