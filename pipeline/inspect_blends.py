"""Blender background worker. Inspect files without saving or executing scene scripts."""
import json
import sys
from pathlib import Path

import bpy

RENDERABLE = {"MESH", "CURVE", "SURFACE", "FONT", "META", "CURVES", "POINTCLOUD"}


def inspect(path):
    bpy.ops.wm.open_mainfile(filepath=path, load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    objects = list(scene.objects)
    names = [obj.name for obj in objects] + [c.name for c in scene.collection.children_recursive]
    textures = {
        bpy.path.abspath(im.filepath, library=im.library)
        for im in bpy.data.images
        if im.filepath and im.source in {"FILE", "TILED", "SEQUENCE", "MOVIE"} and not im.packed_files
    }
    dependencies = {bpy.path.abspath(lib.filepath, library=lib.parent) for lib in bpy.data.libraries}
    hidden = [c.name for c in scene.collection.children_recursive if c.hide_render]
    return {
        "blender_version": bpy.app.version_string,
        "scene_count": len(bpy.data.scenes),
        "active_scene": scene.name,
        "unit_system": scene.unit_settings.system,
        "unit_scale_m": scene.unit_settings.scale_length,
        "cameras": [{"name": o.name, "type": o.data.type} for o in objects if o.type == "CAMERA"],
        "renderable_count": sum(o.type in RENDERABLE for o in objects),
        "armature_count": sum(o.type == "ARMATURE" for o in objects),
        "hidden_collections": sorted(hidden),
        "names": sorted(set(names)),
        "external_paths": sorted(textures | dependencies),
    }


def main():
    request_path, output_path = map(Path, sys.argv[sys.argv.index("--") + 1:])
    files = json.loads(request_path.read_text(encoding="utf-8"))
    # JSONL retains completed inspections if a corrupt file terminates Blender.
    with output_path.open("w", encoding="utf-8") as stream:
        for file in files:
            try:
                report = inspect(file["path"])
                row = {"key": file["key"], "inspection": report}
            except Exception as exc:
                row = {"key": file["key"], "error": f"{type(exc).__name__}: {exc}"}
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()


if __name__ == "__main__":
    main()
