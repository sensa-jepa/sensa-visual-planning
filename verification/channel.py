"""A bounded observation/action stream. No remote commands, files or executable objects."""

import hashlib
import json
import os
import socket
import ssl
import struct
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROTOCOL = (HERE / "protocol.json").read_bytes()
SPEC = json.loads(PROTOCOL)
WIDTH = {"pusht": 2, "fourroom": 2, "ant": 8, "cube": 5}
MODES = ("sample", "series", "challenge")
SIZES = dict(ant=64, pusht=224, fourroom=224, cube=224)


def require(ok, label):
    if not ok:
        raise ValueError(label)


def roster(kind, mode):
    require(kind in WIDTH and mode in MODES, "unknown protocol")
    require(mode != "challenge" or kind == "pusht", "challenge requires Push-T")
    return (
        [(s, i) for s in (42, 43, 44) for i in range(50)]
        if mode == "series"
        else [(42, 0)]
    )


def local_address(addr):
    require(addr == "127.0.0.1", "this comparison runs on loopback only")
    return addr


def secure(sock, server, *, key=None):
    if key is None:
        key = bytes.fromhex(os.environ.pop("BENCH_SESSION"))
    require(
        len(key) == 32 and ssl.HAS_PSK,
        "a private session key and TLS PSK support are required",
    )
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER if server else ssl.PROTOCOL_TLS_CLIENT)
    # CPython 3.13's PSK interface with a single authenticated, ephemeral-key suite.
    ctx.minimum_version = ctx.maximum_version = ssl.TLSVersion.TLSv1_2
    ctx.set_ciphers("ECDHE-PSK-CHACHA20-POLY1305")
    if server:
        ctx.set_psk_server_callback(
            lambda who: key if who == "visual-planning" else b""
        )
    else:
        # The one-use pre-shared key authenticates both peers instead of certificates.
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_REQUIRED
        ctx.set_psk_client_callback(lambda hint: ("visual-planning", key))
    sock.settimeout(90)
    if sock.family in (socket.AF_INET, socket.AF_INET6):
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return ctx.wrap_socket(sock, server_side=server)


def read(sock, n):
    out = bytearray(n)
    v = memoryview(out)
    while len(v):
        size = sock.recv_into(v)
        if not size:
            raise EOFError("incomplete exchange")
        v = v[size:]
    return bytes(out)


def header(kind, mode):
    roster(kind, mode)
    return hashlib.sha256(PROTOCOL + kind.encode() + b"/" + mode.encode()).digest()


def pack(data):
    data = zlib.compress(data, 1)
    return struct.pack("!I", len(data)) + data


def unpack(sock, size):
    n = struct.unpack("!I", read(sock, 4))[0]
    require(0 < n <= size + 1024, "packet length")
    z = zlib.decompressobj()
    raw = z.decompress(read(sock, n), size + 1)
    require(
        len(raw) == size and z.eof and not z.unused_data and not z.unconsumed_tail,
        "observation length",
    )
    return raw


def size(kind, final):
    return SIZES[kind] ** 2 * 3 * (1 if final else 2) + (27 * 8 if kind == "ant" else 0)
