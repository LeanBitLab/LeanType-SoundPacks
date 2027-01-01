#!/usr/bin/env python3
"""Turn a folder or .zip of key sounds into a finished pack in packs/:

    python tools/new_pack.py my-sounds/

It asks for the name, author, license and source (or pass them, see --help). The
file names decide which key a sound is for: "space", "backspace" or "delete",
"enter" or "return", "shift" or "caps", "symbol". All others are for normal keys,
several files for one key are played at random. Sounds of a key going up
("release", "up") are left out. Needs: pip install numpy scipy soundfile
"""
import argparse
import json
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

from make_release import LICENSES, ROOT
from optimize_audio import FORMATS, optimize
from validate_pack import MAX_VARIANTS_PER_EVENT, ValidationError, fail, validate_dir

MAX_INPUT_BYTES = 200 * 1024 * 1024
QUESTIONS = {
    "name": "Name of the pack",
    "summary": "Short description",
    "author": "Who made the sounds",
    "license": f"License ({', '.join(LICENSES)})",
    "source": "Where the sounds come from (a link, or for example: own recording)",
}


def key_of(path: Path) -> str | None:
    """The sound event for a file, None for the sound of a key going up."""
    words = re.findall(r"[A-Z]?[a-z]+|[A-Z]+", str(path.with_suffix("")))
    words = [word.lower() for word in words]
    if {"release", "up", "keyup"} & set(words):
        return None
    if "backspace" in "".join(words) or {"delete", "del"} & set(words):
        return "delete"
    for key, names in {
        "space": {"space", "spacebar"},
        "return": {"enter", "return"},
        "shift": {"shift", "caps", "capslock"},
        "symbol": {"symbol", "symbols"},
    }.items():
        if names & set(words):
            return key
    return "default"


def unpack(source: Path, folder: Path) -> Path:
    if source.is_dir():
        return source
    if not zipfile.is_zipfile(source):
        fail(f"{source} is not a folder or a .zip")
    with zipfile.ZipFile(source) as archive:
        if sum(info.file_size for info in archive.infolist()) > MAX_INPUT_BYTES:
            fail(f"{source} is too large")
        archive.extractall(folder)
    return folder


def create(source: Path, info: dict, packs_dir: Path, max_ms: float | None = None) -> Path:
    slug = re.sub(r"[^a-z0-9]+", "-", info["name"].lower()).strip("-")
    if not slug:
        fail("The name needs at least one letter from a to z or a digit.")
    if info["license"] not in LICENSES:
        fail(f"Use one of these licenses: {', '.join(LICENSES)}")
    pack = packs_dir / slug
    if pack.exists():
        fail(f"packs/{slug} already exists.")

    with tempfile.TemporaryDirectory() as temp:
        folder = unpack(source, Path(temp) / "in")
        sounds: dict[str, list[Path]] = {}
        for path in sorted(folder.rglob("*")):
            relative = path.relative_to(folder)
            if path.suffix.lower() not in FORMATS or any(part.startswith((".", "__MACOSX")) for part in relative.parts):
                continue
            key = key_of(relative)
            print(f"  {relative}: {key or 'left out, key going up'}")
            if key:
                sounds.setdefault(key, []).append(path)
        if "default" not in sounds:
            fail(f"No sound for normal keys found in {source} ({', '.join(FORMATS)}).")

        # built aside, so that a failure leaves nothing behind in packs/
        built = Path(temp) / slug
        (built / "audio").mkdir(parents=True)
        events = {}
        for key, paths in sounds.items():
            if len(paths) > MAX_VARIANTS_PER_EVENT:
                fail(f"{len(paths)} sounds for {key}, the most is {MAX_VARIANTS_PER_EVENT}.")
            names = [f"{key}_{i}" for i in range(1, len(paths) + 1)] if len(paths) > 1 else [key]
            for path, name in zip(paths, names):
                shutil.copyfile(path, built / "audio" / (name + path.suffix.lower()))
            events[f"keypress.{key}"] = {
                "files": [f"audio/{name}.ogg" for name in names],
                "mode": "random" if len(names) > 1 else "single",
                "volume": 1.0,
            }
        optimize(built, max_ms)
        manifest = {
            "schemaVersion": 1,
            "id": f"dev.leantype.sounds.{slug}",
            "name": info["name"],
            "summary": info["summary"],
            "versionCode": 1,
            "versionName": "1.0.0",
            "author": info["author"],
            "license": info["license"],
            "defaultMasterVolume": 0.85,
            "preview": events["keypress.default"]["files"][0],
            "sounds": events,
        }
        (built / "pack.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (built / "license.txt").write_text(
            f"Sounds: {info['author']}\nSource: {info['source']}\n"
            f"License: {info['license']} (https://spdx.org/licenses/{info['license']}.html)\n"
            "Trimmed and adjusted in volume for LeanType.\n", encoding="utf-8")
        validate_dir(built)
        shutil.copytree(built, pack)
    return pack


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sounds", type=Path, help="folder or .zip with the sounds")
    for field, question in QUESTIONS.items():
        parser.add_argument(f"--{field}", help=question)
    parser.add_argument("--max-ms", type=float, help="cut longer sounds, for example to leave out the key going up")
    args = parser.parse_args()
    try:
        info = {}
        for field, question in QUESTIONS.items():
            info[field] = (getattr(args, field) or input(f"{question}: ")).strip()
            if not info[field]:
                fail(f"{field} is required")
        pack = create(args.sounds, info, ROOT / "packs", args.max_ms)
    except ValidationError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(f"Done: packs/{pack.name}. Commit this folder and open a pull request.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
