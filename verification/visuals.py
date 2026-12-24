"""Optional display of the simulator's observations. The judge never reads these files."""

import hashlib
import struct
import zlib

from PIL import Image, ImageDraw, ImageFont

from channel import SIZES, require, size

NAMES = {
    "ant": "Visual AntMaze",
    "pusht": "Push-T",
    "fourroom": "FourRoom Distractors",
    "cube": "OGBench Cube",
}


class Frames:
    def __init__(self, kind, budget):
        self.kind, self.budget = kind, budget
        self.images = []
        self.goal = None

    def observe(self, packet):
        final = len(self.images) == self.budget
        width = SIZES[self.kind]
        require(struct.unpack("!I", packet[:4])[0] == len(packet) - 4, "packet")
        raw = zlib.decompress(packet[4:])
        require(len(raw) == size(self.kind, final), "image length")
        n = width**2 * 3
        self.images.append(raw[:n])
        if self.goal is None:
            self.goal = raw[n : 2 * n]

    def render(self, first, digest, path, seed=42, task=0, live=False):
        require(len(self.images) == self.budget + 1, "frame count")
        actual = "".join(hashlib.sha256(b).hexdigest() for b in self.images[1:])
        require(hashlib.sha256(actual.encode()).hexdigest() == digest, "RGB sequence")
        edge = SIZES[self.kind]

        def resize(raw, n):
            im = Image.frombytes("RGB", (edge, edge), raw)
            return im.resize(
                (n, n),
                Image.Resampling.NEAREST if edge == 64 else Image.Resampling.LANCZOS,
            )

        ink, accent, grey = "#14283C", "#09685F", "#455E70"

        def font(n):
            try:
                return ImageFont.truetype("DejaVuSans.ttf", n)
            except OSError:
                return ImageFont.load_default(size=n)

        title, label, small = font(18), font(15), font(13)
        canvas = Image.new("RGB", (482, 355), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text((10, 7), NAMES[self.kind], font=title, fill=ink)
        draw.text(
            (471, 9),
            f"Task {task}   /   Seed {seed}",
            font=small,
            anchor="ra",
            fill=grey,
        )
        canvas.paste(resize(self.goal, 180), (292, 72))
        draw.text((292, 48), "Target", font=label, fill=grey)
        draw.text(
            (292, 263),
            "Live controller" if live else "Recorded action replay",
            font=small,
            fill=grey,
        )
        frames = []
        for t, raw in enumerate(self.images):
            image = canvas.copy()
            image.paste(resize(raw, 256), (10, 40))
            d = ImageDraw.Draw(image)
            d.text((10, 304), f"Step {t} / {self.budget}", font=label, fill=ink)
            if first is not None and t >= first:
                d.text(
                    (472, 304),
                    f"First success at step {first}",
                    font=label,
                    fill=accent,
                    anchor="ra",
                )
            d.rectangle((10, 333, 471, 338), fill="#E4EAEC")
            if t:
                d.rectangle(
                    (10, 333, 10 + round(461 * t / self.budget), 338), fill=accent
                )
            frames.append(image)
        times = [max(45, round(7500 / self.budget))] * len(frames)
        times[0] += 500
        times[-1] += 800
        if first is not None:
            times[first] += 500
        path.parent.mkdir(exist_ok=True)
        frames[0].save(
            path,
            format="WEBP",
            save_all=True,
            append_images=frames[1:],
            lossless=True,
            method=2,
            duration=times,
            loop=0,
        )
        with Image.open(path) as check:
            require(check.n_frames == len(frames), "animation length")
        return hashlib.sha256(path.read_bytes()).hexdigest()
