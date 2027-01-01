#!/usr/bin/env python3
"""Build a release from packs/: one zip per pack, index.json and notes.md in release/.

CI runs this (.github/workflows/build.yml). Publishing the draft release commits
its index.json, which is the one LeanType reads (.github/workflows/publish.yml).
Every release holds all packs, because LeanType also links to releases/latest.
"""
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

from package_pack import write_zip
from validate_pack import ValidationError, fail, validate_dir

REPO = "LeanBitLab/LeanType-SoundPacks"
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "release"
# free licenses that let us share the sounds (SPDX names)
LICENSES = ("CC0-1.0", "CC-BY-3.0", "CC-BY-4.0", "CC-BY-SA-4.0", "MIT", "Apache-2.0", "GPL-2.0", "GPL-3.0")


def build(old: dict, packs_dir: Path, out: Path) -> tuple[dict, str]:
    """Returns the new index and the release notes; the notes are empty if no pack changed."""
    number = old.get("release", 0) + 1
    published = {pack["id"]: pack for pack in old["packs"]}
    order = {pack_id: position for position, pack_id in enumerate(published)}
    packs, changes = [], []

    for pack_dir in sorted(path.parent for path in packs_dir.glob("*/pack.json")):
        if not re.fullmatch(r"[A-Za-z0-9._-]+", pack_dir.name):  # the name goes into links
            fail(f"packs/{pack_dir.name}: use only letters, digits, '.', '_' and '-' in the folder name.")
        manifest = validate_dir(pack_dir.resolve())
        if manifest.get("license") not in LICENSES:
            fail(f"packs/{pack_dir.name}: license must be one of {', '.join(LICENSES)}.")
        zip_path = out / f"{pack_dir.name}.zip"
        write_zip(pack_dir.resolve(), zip_path)

        entry = {key: value for key, value in manifest.items() if key != "sounds"}
        entry["file"] = zip_path.name
        entry["sha256"] = hashlib.sha256(zip_path.read_bytes()).hexdigest()
        entry["sizeBytes"] = zip_path.stat().st_size
        entry["downloadUrl"] = f"https://github.com/{REPO}/releases/download/v{number}/{zip_path.name}"
        if manifest.get("preview"):
            entry["previewUrl"] = (
                f"https://raw.githubusercontent.com/{REPO}/main/packs/{pack_dir.name}/{manifest['preview']}"
            )
        packs.append(entry)

        before = published.pop(entry["id"], None)
        if before is None:
            changes.append(f"- {entry['name']}: new")
        elif entry["versionCode"] > before["versionCode"]:
            changes.append(f"- {entry['name']}: {before['versionName']} -> {entry['versionName']}")
        elif "release" in old and entry["sha256"] != before["sha256"]:  # zips before v1 were built differently
            fail(f"packs/{pack_dir.name} changed: raise versionCode and versionName in its pack.json.")

    if len({pack["id"] for pack in packs}) != len(packs):
        fail("Two packs have the same id.")
    if published:
        fail(f"Published packs are missing from packs/: {', '.join(published)}")

    # packs keep their place in the list, new ones go to the end
    packs.sort(key=lambda pack: order.get(pack["id"], len(order)))
    if "release" not in old:
        changes.append("- First release with the packs as release files.")
    index = {"schemaVersion": 1, "release": number, "packs": packs}
    if not changes:
        return index, ""
    return index, "\n".join([
        f"## Updated in v{number}", "", *changes, "", "## All sound packs", "",
        "LeanType downloads these from **Settings → Plugins → Keypress Audio**. "
        "To install one by hand, download its zip and pick it with **Import**.", "",
        table(index), "",
    ])


def table(index: dict) -> str:
    rows = ["| Pack | Description | License | Download |", "|---|---|---|---|"]
    for pack in index["packs"]:
        cells = [f"**{pack['name']}**", pack.get("summary") or "", pack.get("license") or ""]
        cells = [cell.replace("|", "\\|").replace("\n", " ") for cell in cells]
        size = f"{pack['sizeBytes'] / 1024:.0f} KB"
        rows.append(f"| {' | '.join(cells)} | [{size}]({pack['downloadUrl']}) |")
    return "\n".join(rows)


def update_readme() -> None:
    """Called after publishing: puts the table of the published index into the README."""
    index = json.loads((ROOT / "index.json").read_text(encoding="utf-8"))
    readme = ROOT / "README.md"
    start, end = "<!-- packs start -->", "<!-- packs end -->"
    before, rest = readme.read_text(encoding="utf-8").split(start)
    readme.write_text(f"{before}{start}\n{table(index)}\n{end}{rest.split(end)[1]}", encoding="utf-8")


def main() -> int:
    if sys.argv[1:] == ["--readme"]:
        update_readme()
        return 0
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir()
    old = json.loads((ROOT / "dist" / "index.json").read_text(encoding="utf-8"))
    try:
        index, notes = build(old, ROOT / "packs", OUT)
    except ValidationError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    (OUT / "index.json").write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "notes.md").write_text(notes, encoding="utf-8")
    tag = f"v{index['release']}" if notes else ""
    print(f"{len(index['packs'])} packs OK, " + (f"release {tag}" if tag else "nothing new to release"))
    if "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
            output.write(f"tag={tag}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
