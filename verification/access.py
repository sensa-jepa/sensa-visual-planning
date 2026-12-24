"""GitHub rendezvous and transport for a single researcher-controlled experiment."""

import base64
from contextlib import contextmanager, suppress
import json
import re
import socket
import subprocess
import threading
import time

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

REPO = "sensa-jepa/sensa-visual-planning"
BASE = "repos/" + REPO
THREAD = BASE + "/issues/3"
COMMENTS = THREAD + "/comments"
OWNER = 372736754
THREAD_ID = 7220594013
GAMES = ("ant", "pusht", "fourroom", "cube")
REQUEST = "SenSa research request v1"
RESPONSE = "SenSa research connection v1"
HOST = r"[a-z0-9][a-z0-9-]{1,61}[a-z0-9]\.trycloudflare\.com"
REQUEST_TTL = 3600
ENDPOINT_TTL = 120
LIMIT = 65536


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def github(path, body=None, method="GET"):
    args = ["gh", "api", "--hostname", "github.com", "--method", method, path]
    if body is not None:
        args += ["--input", "-"]
    res = subprocess.run(
        args,
        input=json.dumps(body).encode() if body is not None else None,
        capture_output=True,
        timeout=30,
    )
    if res.returncode:
        raise RuntimeError(
            "GitHub request failed. Check gh auth status and your repository access."
        )
    return json.loads(res.stdout) if res.stdout.strip() else None


def verify_queue(api=None):
    if api is None:
        api = github
    issue = api(THREAD)
    check(
        issue.get("id") == THREAD_ID
        and issue.get("user", {}).get("id") == OWNER
        and not issue.get("locked")
        and "pull_request" not in issue,
        "Research queue unavailable",
    )


def request(kind):
    check(kind in GAMES, "invalid environment")
    private = rsa.generate_private_key(public_exponent=65537, key_size=3072)
    raw = private.public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    return private, f"{REQUEST} / {kind}\n\n" + base64.b64encode(raw).decode("ascii")


def parse(body):
    if not isinstance(body, str) or len(body) > 750:
        return None
    match = re.fullmatch(
        re.escape(REQUEST)
        + r" / (ant|pusht|fourroom|cube)\r?\n\r?\n([A-Za-z0-9+/=]{560,600})",
        body,
    )
    if not match:
        return None
    try:
        from cryptography.exceptions import UnsupportedAlgorithm

        raw = base64.b64decode(match[2], validate=True)
        key = serialization.load_der_public_key(raw)
        if (
            isinstance(key, rsa.RSAPublicKey)
            and key.key_size == 3072
            and key.public_numbers().e == 65537
        ):
            return match[1], key
    except (ValueError, TypeError, UnsupportedAlgorithm):
        return None


def scheme(request_id, game):
    label = f"{REPO}/{THREAD_ID}/{request_id}/{game}".encode()
    return padding.OAEP(
        mgf=padding.MGF1(algorithm=hashes.SHA256()),
        algorithm=hashes.SHA256(),
        label=label,
    )


def answer(public, number, kind, host, ticket, key):
    check(re.fullmatch(HOST, host) and len(ticket) == len(key) == 32, "invalid session")
    body = json.dumps(
        [host, ticket.hex(), key.hex(), int(time.time()) + ENDPOINT_TTL],
        separators=(",", ":"),
    ).encode()
    token = base64.b64encode(public.encrypt(body, scheme(number, kind))).decode("ascii")
    return f"{RESPONSE} / {number}\n\n{token}"


def unlock(comment, private, number, kind):
    if comment.get("user", {}).get("id") != OWNER:
        return None
    body = comment.get("body") or ""
    prefix = f"{RESPONSE} / {number}\n\n"
    if not body.startswith(prefix) or len(body) > 650:
        return None
    data = private.decrypt(
        base64.b64decode(body[len(prefix) :], validate=True), scheme(number, kind)
    )
    host, ticket, key, expires = json.loads(data)
    check(
        re.fullmatch(HOST, host)
        and re.fullmatch("[0-9a-f]{64}", ticket)
        and re.fullmatch("[0-9a-f]{64}", key)
        and type(expires) is int
        and time.time() <= expires + 15,
        "expired or invalid session",
    )
    return host, ticket, bytes.fromhex(key)


def remove_own(n):
    with suppress(Exception):
        github(f"{BASE}/issues/comments/{int(n)}", method="DELETE")


def reserve(kind, timeout):
    verify_queue()
    private, body = request(kind)
    item = github(COMMENTS, {"body": body}, "POST")
    number = item["id"]
    print(
        f"Waiting for SenSa (request {number}). Keep this process running.", flush=True
    )
    deadline = time.monotonic() + min(timeout, REQUEST_TTL)
    try:
        while time.monotonic() < deadline:
            time.sleep(5)
            try:
                replies = github(COMMENTS + "?per_page=100&sort=created&direction=desc")
            except (subprocess.TimeoutExpired, RuntimeError):
                time.sleep(8)
                continue
            for reply in replies:
                result = unlock(reply, private, number, kind)
                if result:
                    return result
                if (
                    reply.get("user", {}).get("id") == OWNER
                    and reply.get("body") == f"SenSa unavailable / {number}"
                ):
                    raise RuntimeError(
                        "The controller could not open this session. Try again later."
                    )
        raise TimeoutError(
            "Research queue timed out. No experiment was started on this client."
        )
    finally:
        remove_own(number)


def forward(ws, raw):
    """Bridge encrypted TLS bytes. Never interpret the observations or actions."""

    def from_socket():
        try:
            while data := raw.recv(LIMIT):
                ws.send(data)
        except Exception:
            pass
        finally:
            with suppress(Exception):
                ws.close()

    pump = threading.Thread(target=from_socket, daemon=True)
    pump.start()
    try:
        while True:
            data = ws.recv(timeout=100)
            if not isinstance(data, bytes) or not 0 < len(data) <= LIMIT:
                return
            raw.sendall(data)
    except Exception:
        pass
    finally:
        with suppress(OSError):
            raw.shutdown(socket.SHUT_RDWR)
        raw.close()
        with suppress(Exception):
            ws.close()
        pump.join(3)


def dial(host, ticket):
    from websockets.sync.client import connect
    from websockets.exceptions import InvalidStatus

    check(
        re.fullmatch(HOST, host) and re.fullmatch("[0-9a-f]{64}", ticket),
        "invalid endpoint",
    )
    # A connected socket prevents redirection to any other host.
    for attempt in range(12):
        sock = None
        try:
            sock = socket.create_connection((host, 443), timeout=7)
            return connect(
                f"wss://{host}/session",
                sock=sock,
                server_hostname=host,
                additional_headers={"Authorization": "Bearer " + ticket},
                proxy=None,
                user_agent_header=None,
                open_timeout=9,
                close_timeout=2,
                compression=None,
                max_size=LIMIT,
                max_queue=4,
            )
        except (OSError, InvalidStatus) as exc:
            if sock is not None:
                sock.close()
            if isinstance(exc, InvalidStatus) and exc.response.status_code not in (
                502,
                503,
                504,
                530,
            ):
                raise RuntimeError("The service refused the request.") from None
            if attempt == 11:
                raise RuntimeError("Session endpoint unreachable.") from None
            time.sleep(2)


@contextmanager
def connection(kind, timeout):
    import channel

    host, ticket, key = reserve(kind, timeout)
    ws = dial(host, ticket)
    local, relay = socket.socketpair()
    pump = threading.Thread(target=forward, args=(ws, relay), daemon=True)
    pump.start()
    try:
        with local, channel.secure(local, True, key=key) as conn:
            print("Connected to SenSa.", flush=True)
            yield conn
    finally:
        with suppress(Exception):
            ws.close()
        pump.join(4)
