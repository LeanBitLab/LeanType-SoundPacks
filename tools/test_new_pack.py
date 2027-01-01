"""python -m unittest discover tools"""
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

from new_pack import create, key_of
from validate_pack import ValidationError

INFO = {"name": "Test Clicks!", "summary": "s", "author": "a", "license": "CC0-1.0", "source": "own recording"}


def click(path: Path, rate=44100, silence=0.2, channels=2):
    path.parent.mkdir(parents=True, exist_ok=True)
    time = np.arange(int(rate * 0.08)) / rate
    hit = 0.3 * np.sin(2 * np.pi * 900 * time) * np.exp(-time * 60)
    sf.write(path, np.column_stack([np.concatenate([np.zeros(int(rate * silence)), hit])] * channels), rate)


class NewPackTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.sounds, self.packs = self.root / "in", self.root / "packs"
        self.packs.mkdir()

    def test_file_names(self):
        for name, key in {
            "BACKSPACE.mp3": "delete", "back space.wav": "delete", "SpaceBar.wav": "space", "press/ENTER.mp3": "return",
            "caps-lock.ogg": "shift", "GENERIC_R0.mp3": "default", "key1.wav": "default", "upper.wav": "default",
            "release/ENTER.mp3": None, "KeyUp.wav": None, "a_up.wav": None,
        }.items():
            self.assertEqual(key_of(Path(name)), key, name)

    def test_folder(self):
        for name in ("a.wav", "b.flac", "Space.WAV", "release/a.wav"):
            click(self.sounds / name)
        pack = create(self.sounds, INFO, self.packs)
        self.assertEqual(pack.name, "test-clicks")
        events = json.loads((pack / "pack.json").read_text())["sounds"]
        self.assertEqual(events["keypress.default"]["files"], ["audio/default_1.ogg", "audio/default_2.ogg"])
        self.assertEqual(events["keypress.space"]["files"], ["audio/space.ogg"])
        self.assertEqual(len(list((pack / "audio").iterdir())), 3)
        audio, rate = sf.read(pack / "audio" / "space.ogg")
        self.assertEqual((rate, audio.ndim), (48000, 1))
        self.assertLess(np.argmax(np.abs(audio) > 0.1), rate * 0.005)  # 200 ms of silence are gone
        self.assertAlmostEqual(20 * np.log10(np.abs(audio).max()), -2, delta=1)
        self.assertRaises(ValidationError, create, self.sounds, INFO, self.packs)  # exists already

    def test_zip(self):
        click(self.root / "a.wav")
        with zipfile.ZipFile(self.root / "in.zip", "w") as archive:
            archive.write(self.root / "a.wav", "my sounds/a.wav")
            archive.writestr("__MACOSX/my sounds/._a.wav", b"junk")
        pack = create(self.root / "in.zip", INFO, self.packs)
        self.assertEqual([p.name for p in (pack / "audio").iterdir()], ["default.ogg"])

    def test_bad_input_leaves_nothing_behind(self):
        click(self.sounds / "space.wav")
        bad = [(self.sounds, INFO), (self.root / "missing", INFO)]
        good = self.root / "good"
        click(good / "a.wav")
        bad += [(good, INFO | {"license": "CC-BY-NC-4.0"}), (good, INFO | {"name": "!!"})]
        silent, broken = self.root / "silent", self.root / "broken"
        silent.mkdir(), broken.mkdir()
        sf.write(silent / "a.wav", np.zeros(4800), 48000)
        (broken / "a.wav").write_bytes(b"no audio")
        for source, info in bad + [(silent, INFO), (broken, INFO)]:
            self.assertRaises(ValidationError, create, source, info, self.packs)
        self.assertEqual(list(self.packs.iterdir()), [])
        create(good, INFO, self.packs)  # the same call works with good input


if __name__ == "__main__":
    unittest.main()
