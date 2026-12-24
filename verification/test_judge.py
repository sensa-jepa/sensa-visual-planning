"""Boundary checks without a controller, benchmark data or a live socket."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import channel
import judge
import numpy as np


class Input:
    def __init__(self, raw):
        self.raw = raw

    def sendall(self, _):
        pass

    def recv_into(self, buffer):
        n = min(len(self.raw), len(buffer), 17)
        buffer[:n], self.raw = self.raw[:n], self.raw[n:]
        return n


class Checks(unittest.TestCase):
    def test_scopes(self):
        for k in channel.WIDTH:
            self.assertEqual(len(set(channel.roster(k, "series"))), 150)
            self.assertEqual(len(channel.roster(k, "sample")), 1)
            self.assertNotEqual(
                channel.header(k, "sample"), channel.header(k, "series")
            )
        with self.assertRaises(ValueError):
            channel.roster("ant", "challenge")

    def test_disagree(self):
        result = {
            "steps_to_success": [2],
            "episode_successes": [True],
            "success_rate": 100,
        }

        def verify(events, trunc, n):
            return judge.score(events, trunc, 2, result, [0] * n)

        self.assertEqual(verify([False, True], [False, False], 2), 2)
        for args in [
            ([True, False], [0, 0], 2),
            ([0, 0], [0, 0], 2),
            ([0, 1], [0, 1], 2),
            ([0, 1], [0, 0], 1),
        ]:
            with self.assertRaises(ValueError):
                verify(*args)
        result["episode_successes"] = [False]
        with self.assertRaises(ValueError):
            verify([False, True], [0, 0], 2)

    def test_bad_actions(self):
        for x in (np.nan, np.inf, 1.001, -1.001):
            peer = Input(np.array([x, 0], dtype="<f8").tobytes())
            agent = judge.Policy(peer, "pusht", [])
            with patch.object(agent, "observe"):
                with self.assertRaises(ValueError):
                    agent.get_action({})

    def test_messages(self):
        raw = bytes(range(256)) * 21
        self.assertEqual(channel.unpack(Input(channel.pack(raw)), len(raw)), raw)
        with self.assertRaises(EOFError):
            channel.unpack(Input(channel.pack(raw)[:-1]), len(raw))
        with self.assertRaises(ValueError):
            channel.unpack(Input(channel.pack(raw)), len(raw) - 1)
        with self.assertRaises(ValueError):
            channel.local_address("0.0.0.0")


if __name__ == "__main__":
    unittest.main()
