"""Offline protocol checks. No account, controller, relay or task files required."""

import sys
import time
from pathlib import Path
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import access
import session


class Admission(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.key, cls.body = access.request("cube")
        cls.host = "example-research.trycloudflare.com"

    def test_request(self):
        game, pub = access.parse(self.body)
        self.assertEqual(game, "cube")
        self.assertEqual(pub.public_numbers(), self.key.public_key().public_numbers())
        for s in (
            None,
            "",
            self.body + "!",
            self.body.replace("cube", "arbitrary"),
            self.body.replace("cube", "cube\n"),
            self.body * 2,
        ):
            self.assertIsNone(access.parse(s))

    def test_binding(self):
        response = access.answer(
            self.key.public_key(), 132, "cube", self.host, b"a" * 32, b"b" * 32
        )
        item = dict(body=response, user=dict(id=access.OWNER))
        self.assertEqual(
            access.unlock(item, self.key, 132, "cube"),
            (self.host, (b"a" * 32).hex(), b"b" * 32),
        )
        self.assertIsNone(access.unlock(item, self.key, 134, "cube"))
        self.assertIsNone(
            access.unlock(dict(item, user=dict(id=1)), self.key, 132, "cube")
        )
        with self.assertRaises(ValueError):
            access.unlock(item, self.key, 132, "ant")
        with (
            patch.object(time, "time", return_value=time.time() + 180),
            self.assertRaises(ValueError),
        ):
            access.unlock(item, self.key, 132, "cube")
        with self.assertRaises(ValueError):
            access.answer(
                self.key.public_key(), 132, "cube", "localhost", b"a" * 32, b"b" * 32
            )

    def test_exchange(self):
        removed = []

        def api(path, body=None, method="GET"):
            if path == access.THREAD:
                return dict(id=access.THREAD_ID, user=dict(id=access.OWNER))
            if method == "POST":
                self.assertEqual(path, access.COMMENTS)
                return dict(id=132)
            if method == "DELETE":
                removed.append(path)
                return
            return [
                dict(
                    body=access.answer(
                        self.key.public_key(),
                        132,
                        "cube",
                        self.host,
                        b"a" * 32,
                        b"b" * 32,
                    ),
                    user=dict(id=access.OWNER),
                )
            ]

        with (
            patch.object(access, "github", side_effect=api),
            patch.object(time, "sleep"),
            patch.object(access, "request", return_value=(self.key, self.body)),
        ):
            self.assertEqual(
                access.reserve("cube", 60), (self.host, (b"a" * 32).hex(), b"b" * 32)
            )
        self.assertEqual(removed, [access.BASE + "/issues/comments/132"])

    def test_limits(self):
        for kind in access.GAMES:
            pairs = session.checked(session.plan(kind, 50, 3))
            self.assertEqual(len(pairs), 150)
            for p in (
                [],
                pairs + [pairs[0]],
                [(42, 1), (42, 1)],
                [(41, 0)],
                [(42, 50)],
                [(42, False)],
            ):
                with self.assertRaises(ValueError):
                    session.checked(p)


if __name__ == "__main__":
    unittest.main()
