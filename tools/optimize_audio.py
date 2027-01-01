#!/usr/bin/env python3
"""Prepare recorded key sounds for a phone: python tools/optimize_audio.py packs/<name> [...]

Mixes to mono, cuts the quiet key travel before the hit and the silence at the
end, converts to 48 kHz (what most phones play natively) and makes the pack as
loud as the others. Run it once, on the original recordings: every run encodes
the sound again. Needs: pip install numpy scipy soundfile
"""
import sys
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

RATE = 48000
PEAK = 10 ** (-2 / 20)  # -2 dBFS, like generate_all_soundpacks.py


def samples(ms: float) -> int:
    return int(RATE * ms / 1000)


def trim(audio: np.ndarray) -> np.ndarray:
    level = np.abs(audio)
    # measured against the first 50 ms: the release of the key can be louder than the press
    press = level[:samples(50)].max()
    start = max(0, int(np.argmax(level > press * 0.2)) - samples(2))
    end = min(len(audio), int(np.nonzero(level > level.max() * 0.01)[0][-1]) + samples(5))
    audio = audio[start:end].copy()
    fade_in, fade_out = samples(1), samples(5)
    if start > 0:  # a recording that begins with the hit would lose it
        audio[:fade_in] *= np.linspace(0, 1, fade_in)
    audio[-fade_out:] *= np.linspace(1, 0, fade_out)
    return audio


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    for pack in map(Path, sys.argv[1:]):
        sounds = {}
        for path in sorted((pack / "audio").glob("*.ogg")):
            audio, rate = sf.read(path, always_2d=True)
            divisor = gcd(RATE, rate)
            sounds[path] = trim(resample_poly(audio.mean(axis=1), RATE // divisor, rate // divisor))
        if not sounds:
            print(f"{pack}: no .ogg files in audio/", file=sys.stderr)
            return 1
        # one gain for the whole pack keeps the natural differences between its sounds
        gain = PEAK / max(np.abs(audio).max() for audio in sounds.values())
        for path, audio in sounds.items():
            sf.write(path, audio * gain, RATE, format="OGG", subtype="VORBIS")
        print(f"{pack}: {len(sounds)} sounds, {20 * np.log10(gain):+.1f} dB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
