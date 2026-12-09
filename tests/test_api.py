"""Portable contract tests. No Blender, private data, or inference server required."""
import json
import tempfile
import unittest
from pathlib import Path

import showrl
from showrl.libraries import ROOT, sha


class Contract(unittest.TestCase):
    def setUp(self):
        cache = ROOT / "runtime"
        cache.mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=cache)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.refs = []
        for i in (1, 2, 3):
            # Only paths, bytes and hashes enter the API under test.
            path = self.root / f"ref {i}.png"
            path.write_bytes(bytes([i]))
            self.refs.append(dict(subject=i, bank_id=f"id{i}", description=f"Actor {i}",
                                  path=path.name, sha256=sha(path)))
        self.save("bank.json", dict(contract=1, references=self.refs))

    def save(self, name, data):
        (self.root / name).write_text(json.dumps(data), encoding="utf-8")

    def sample(self, camera, step=False):
        profile = showrl.CAMERAS[camera]
        cuts = profile["cuts"]
        shots, frames = [], []
        for i, (a, b, style) in enumerate(zip(cuts, cuts[1:], profile["styles"]), 1):
            shots.append(dict(shot_id=i, start_frame=a, end_frame_exclusive=b,
                              style="wide_dolly_out" if style == "wide_dolly" else style))
            for n in range(a, b):
                people = [dict(subject=j, id=j, world_m=[[.5 if step and n == cuts[-1]-1 and j == 3 else 0, 0, 0]],
                               screen_xy_camera_z=[[0], [100*j]]) for j in (1, 2, 3)]
                frames.append(dict(frame=n, shot_id=i, people=people,
                                   entities={str(j): dict(visible_pixels=500) for j in (1, 2, 3, 4)}))
        (self.root / "tracks.jsonl").write_text("\n".join(map(json.dumps, frames)), encoding="utf-8")
        (self.root / "previs.mp4").write_bytes(b"stub")
        self.save("qc.json", dict(decoded_frames=len(frames)))
        self.save("timeline.json", dict(fps=24, size=[768, 432], frames=list(range(len(frames)))))
        self.save("registry.json", [dict(id=4, category="table")])
        self.save("events.json", [dict(shot_id=1, front=3, back=2, peak_fraction=.4)])
        self.save("shots.json", shots)
        self.save("take.json", dict(job=dict(scene_file="test.blend", variant_index=0)))
        self.save("training_record.json", dict(template="sofa_arrival", scene_revision="test", references=self.refs,
                                               previs="previs.mp4", setting="a reading room"))

    def test_cast(self):
        self.assertEqual(showrl.cast(self.root, seed=7), showrl.cast(self.root, seed=7))
        self.assertEqual(showrl.cast(self.root, ["id3", "id2", "id1"])[0]["bank_id"], "id3")
        with self.assertRaises(ValueError):
            showrl.cast(self.root, ["id1"] * 3)
        (self.root / "ref 1.png").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            showrl.cast(self.root)

    def test_caption_and_export(self):
        for camera, seconds in (("classic", 8), ("cinematic", 11)):
            for motion in showrl.MOTIONS:
                step = showrl.profile(camera, motion)["step"]
                self.sample(camera, step)
                out = showrl.export([self.root], self.root / "index.jsonl", model="test", server_root="/data")
                body = json.loads(out.read_text(encoding="utf-8"))["request"]
                self.assertEqual(body["seconds"], seconds)
                self.assertEqual(body["target"]["duration_seconds"], seconds)
                self.assertEqual([c["type"] for c in body["conditions"]], ["video"] + ["image"] * 3)
                self.assertTrue(body["conditions"][1]["uri"].endswith("/ref%201.png"))
                self.assertIn("a reading room", body["prompt"])
                self.assertIn("passes in front of <Subject 2>", body["prompt"])
                self.assertEqual("takes a short step" in body["prompt"], step)
                self.assertEqual("pulls back" in body["prompt"], seconds == 11)
                self.assertEqual(len(showrl.motion_path(self.root, 3)), seconds * 24)

    def test_failed_export_is_atomic(self):
        self.sample("classic")
        out = self.root / "index.jsonl"
        out.write_text("previous", encoding="utf-8")
        (self.root / "ref 1.png").unlink()
        with self.assertRaises(ValueError):
            showrl.export([self.root], out, model="test")
        self.assertEqual(out.read_text(encoding="utf-8"), "previous")

    def test_unknown_camera(self):
        with self.assertRaises(ValueError):
            showrl.profile("fake", "approach_hold")


if __name__ == "__main__":
    unittest.main()
