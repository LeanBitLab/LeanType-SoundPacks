#!/usr/bin/env python3
"""Prepare recorded key sounds for a phone: python tools/optimize_audio.py [--max-ms N] packs/<name> [...]

Mixes to mono, cuts the quiet key travel before the hit and the silence at the
end, converts to 48 kHz (what most phones play natively) and makes the pack as
loud as the others. Files in audio/ are replaced, .wav files become .ogg. Run it
once, on a copy of the original recordings: every run encodes the sound again.
--max-ms cuts longer sounds, for example to leave out the release of the key.
Needs: pip install numpy scipy soundfile
"""
import argparse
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


def trim(audio: np.ndarray, max_ms: float | None) -> np.ndarray:
    level = np.abs(audio)
    # measured against the first 50 ms: the release of the key can be louder than the press
    press = level[:samples(50)].max()
    start = max(0, int(np.argmax(level > press * 0.2)) - samples(2))
    end = min(len(audio), int(np.nonzero(level > level.max() * 0.01)[0][-1]) + samples(5))
    if max_ms:
        end = min(end, start + samples(max_ms))
    audio = audio[start:end].copy()
    fade_in, fade_out = samples(1), samples(5)
    if start > 0:  # a recording that begins with the hit would lose it
        audio[:fade_in] *= np.linspace(0, 1, fade_in)
    audio[-fade_out:] *= np.linspace(1, 0, fade_out)
    return audio


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("packs", nargs="+", type=Path)
    parser.add_argument("--max-ms", type=float)
    args = parser.parse_args()
    for pack in args.packs:
        sounds = {}
        for path in sorted(p for p in (pack / "audio").iterdir() if p.suffix in (".ogg", ".wav")):
            audio, rate = sf.read(path, always_2d=True)
            divisor = gcd(RATE, rate)
            sounds[path] = trim(resample_poly(audio.mean(axis=1), RATE // divisor, rate // divisor), args.max_ms)
        if not sounds:
            print(f"{pack}: no .ogg or .wav files in audio/", file=sys.stderr)
            return 1
        # one gain for the whole pack keeps the natural differences between its sounds
        gain = PEAK / max(np.abs(audio).max() for audio in sounds.values())
        for path, audio in sounds.items():
            path.unlink()
            sf.write(path.with_suffix(".ogg"), audio * gain, RATE, format="OGG", subtype="VORBIS")
        print(f"{pack}: {len(sounds)} sounds, {20 * np.log10(gain):+.1f} dB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
