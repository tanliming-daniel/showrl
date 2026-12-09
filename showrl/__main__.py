"""Run from the checkout with python -B -m showrl."""
import argparse
import contextlib
import json
import sys
from pathlib import Path

from . import CAMERAS, MOTIONS, caption, discover, export, libraries, produce, references, request, scenes
from .paths import camera_path, motion_path
from .libraries import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT, help="Root containing scene/, runs/ and runtime/")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("libraries")
    commands.add_parser("scenes")
    commands.add_parser("references").add_argument("bank", type=Path)
    commands.add_parser("discover").add_argument("--blender", required=True)
    commands.add_parser("caption").add_argument("sample", type=Path)
    for name in ("camera-path", "motion-path"):
        p = commands.add_parser(name)
        p.add_argument("sample", type=Path)
        p.add_argument("--shot", type=int)
        if name == "motion-path":
            p.add_argument("--subject", type=int, required=True)
    run = commands.add_parser("produce")
    run.add_argument("scene")
    run.add_argument("--bank", required=True)
    run.add_argument("--camera", choices=CAMERAS, default="cinematic")
    run.add_argument("--motion", choices=MOTIONS, default="approach_step")
    run.add_argument("--variant", type=int, default=0)
    run.add_argument("--reuse-layout")
    for arg in ("blender", "ffmpeg"):
        run.add_argument("--" + arg, required=True)
    run.add_argument("--codec", default="libx264")
    group = run.add_mutually_exclusive_group()
    group.add_argument("--cast", dest="identities", nargs=3)
    group.add_argument("--cast-seed", type=int)
    for cmd in ("request", "export"):
        p = commands.add_parser(cmd)
        p.add_argument("--model", required=True, help="Served model ID")
        p.add_argument("--seed", type=int, default=42)
        if cmd == "request":
            p.add_argument("sample", type=Path)
            p.add_argument("--media-root", help="Absolute server directory of one sample")
        else:
            p.add_argument("samples", type=Path, nargs="+")
            p.add_argument("-o", "--output", required=True, type=Path)
            p.add_argument("--server-root", help="Absolute server parent of all sample directories")
    args = vars(parser.parse_args())
    cmd = args.pop("action")
    data = args.pop("data")
    if cmd == "caption":
        print(caption(**args), end="")
        return
    with contextlib.redirect_stdout(sys.stderr):
        if cmd == "scenes":
            value = scenes(data / "runs/catalog/catalog.json")
        elif cmd in ("discover", "produce"):
            fn = discover if cmd == "discover" else produce
            value = fn(data=data, **args)
        else:
            fn = {"camera-path": camera_path, "motion-path": motion_path, "libraries": libraries, "references": references, "request": request, "export": export}[cmd]
            value = fn(**args)
    print(json.dumps(value, default=str, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
