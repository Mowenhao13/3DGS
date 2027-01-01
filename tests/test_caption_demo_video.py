import re
import unittest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.caption_demo_video import build_filtergraph


class CaptionTests(unittest.TestCase):
    def test_half_open_intervals(self):
        graph = build_filtergraph()
        self.assertNotIn("between(", graph)
        self.assertEqual(graph.count("drawtext="), 9)
        starts = [0, 6, 14, 19, 24, 29, 34, 38, 44]
        self.assertEqual(re.findall(r"enable='([^']+)'", graph), [
            f"gte(t,{a:.1f})*lt(t,{b:.1f})" for a, b in zip(starts, starts[1:])
        ] + ["gte(t,44.0)"])

    def test_every_frame_has_exactly_one_caption(self):
        ranges = re.findall(r"gte\(t,([\d.]+)\)(?:\*lt\(t,([\d.]+)\))?", build_filtergraph())
        frames = [0] * (52 * 60)
        for a, b in ranges:
            for i in range(int(float(a) * 60), int(float(b) * 60) if b else len(frames)):
                frames[i] += 1
        self.assertEqual(set(frames), {1})

    def test_windows_font_drive_is_escaped(self):
        graph = build_filtergraph("C:/Windows/Fonts/segoeui.ttf")
        self.assertEqual(graph.count(r"fontfile='C\:/Windows/Fonts/segoeui.ttf'"), 9)
