"""Export generic evaluated meshes, source colors, parts, and a stable instance registry."""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import bpy
import numpy as np

CLASSES = [
    ("sofa", r"\b(?:sofa|couch|settee)\b|沙发"),
    ("table", r"\b(?:table|desk)\b|桌"),
    ("chair", r"\b(?:chair|ottoman|stool)\b|椅"),
    ("cabinet", r"\b(?:cabinet|credenza|sideboard)\b"),
    ("lamp", r"\b(?:lamp|lighting fixture)\b"),
    ("plant", r"\b(?:planter|botanical|plant)\b"),
    ("architecture", r"\b(?:envelope|architecture|architectural shell|floor|wall|ceiling|glazing)\b"),
]
SKIP = re.compile(r"glass pane|window glass|glazing plane|reflection card|transparent glazing|cutaway guide", re.I)
SEAT = re.compile(r"\b(?:seat|seating)\b", re.I)
FLOOR = re.compile(r"\b(?:floor|ground|parquet|paving|floorboards?|planks?|boards?)\b", re.I)
SWATCH = {
    "sofa": (0.49, .56, .43), "table": (.55, .34, .20), "chair": (.61, .43, .27),
    "cabinet": (.47, .30, .21), "architecture": (.76, .70, .61),
}


def kind(name):
    return next((c for c, rx in CLASSES if re.search(rx, name, re.I)), None)


def mesh_data(obj, instance, graph):
    mesh = obj.to_mesh(preserve_all_data_layers=False, depsgraph=graph)
    if mesh is None:
        return None
    try:
        mesh.calc_loop_triangles()
        if not len(mesh.loop_triangles):
            return None
        matrix = np.asarray(instance.matrix_world, np.float32)
        xyz = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", xyz)
        world = xyz.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
        tri = np.empty(len(mesh.loop_triangles) * 3, np.int32)
        mesh.loop_triangles.foreach_get("vertices", tri)
        mat = np.empty(len(mesh.loop_triangles), np.int32)
        mesh.loop_triangles.foreach_get("material_index", mat)
        source = np.asarray([list(m.diffuse_color[:3]) if m else [.56,.54,.50]
                             for m in mesh.materials] or [[.56,.54,.50]], np.float32)
        return world, tri.reshape(-1, 3), np.clip(source[mat.clip(0,len(source)-1)],0,1)**.45
    finally:
        obj.to_mesh_clear()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("revision")
    args = p.parse_args(sys.argv[sys.argv.index("--")+1:])
    args.out.mkdir(exist_ok=True, parents=True)
    scene = bpy.context.scene
    scale = scene.unit_settings.scale_length
    src = Path(bpy.data.filepath)
    overrides = src.with_suffix(".showrl.json")
    config = json.loads(overrides.read_text(encoding="utf-8")) if overrides.exists() else {}
    collections = {c.name: c for c in scene.collection.children_recursive}
    for name, show in config.get("collection_visibility", {}).items():
        collections[name].hide_render = not show
        if show:
            collections[name].hide_viewport = False
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    hidden = set()
    for collection in collections.values():
        if collection.hide_render:
            hidden.update(collection.all_objects)
    slots = []
    for entity in config.get("assets", []):
        members = set(entity.get("objects", []))
        for collection in entity.get("collections", []):
            members.update(o.name for o in collections[collection].all_objects)
        slots.append((entity["key"], entity["category"], members))
    registry, parts, excluded = [], [], []
    xyz, faces, colors, ids, part_ids = [], [], [], [], []
    offsets, triangle_offset, groups = 0, 0, {}
    for instance in graph.object_instances:
        obj = instance.object
        original = obj.original
        if original.hide_render or original in hidden or obj.type not in {"MESH","CURVE","SURFACE","FONT","META"}:
            continue
        if SKIP.search(original.name) or (obj.active_material and re.search(r"\b(?:clear glass|window glass|glazing)\b", obj.active_material.name, re.I)):
            excluded.append(original.name)
            continue
        data = mesh_data(obj, instance, graph)
        if data is None:
            continue
        candidates = sorted((c.name for c in original.users_collection), key=str.casefold)
        furniture = [(c, kind(c)) for c in candidates if kind(c) in {"sofa","table","chair","cabinet","lamp","plant"}]
        explicit = [(name, cat) for name, cat, members in slots if original.name in members]
        if len(explicit) > 1:
            raise ValueError(f"Overlapping registry overrides for {original.name}")
        if explicit:
            label, category = explicit[0]
        elif furniture:
            label, category = furniture[0]
            # A collection of multiple chairs/tables commonly holds independent instances.
            if re.search(r"\b(?:chairs|tables|desks|seating suite)\b", label, re.I):
                label = original.parent.name if original.parent else original.name
        else:
            label, category = original.name, kind(original.name) or "context"
        if instance.is_instance:
            suffix = "/".join(str(k) for k in tuple(instance.persistent_id)[1:] if k != 2147483647)
            label = f"{label}@{instance.parent.name if instance.parent else 'instance'}:{suffix}"
        if label not in groups:
            entity = len(registry)+1
            if entity >= 65000:
                raise ValueError("Scene exceeds uint16 registry capacity")
            groups[label] = entity
            slug = hashlib.sha256(label.encode("utf-8")).hexdigest()[:18]
            registry.append(dict(id=entity, asset_uid=f"{args.revision}/{slug}", name=label, category=category, members=[]))
        uid = groups[label]
        registry[uid-1]["members"].append(original.name)
        world, tri, rgb = data
        world *= scale
        pid = len(parts)
        parts.append(dict(name=original.name, id=uid, lo=world.min(0).tolist(), hi=world.max(0).tolist(),
                          seat_hint=bool(SEAT.search(original.name)),
                          floor_hint=bool(FLOOR.search(original.name)),
                          triangle_start=triangle_offset, triangle_count=len(tri)))
        if category in SWATCH:
            rgb = .30*rgb + .70*np.asarray(SWATCH[category],np.float32)
        xyz.append(world)
        faces.append(tri + offsets)
        colors.append(rgb)
        ids.append(np.full(len(tri), uid, np.uint16))
        part_ids.append(np.full(len(tri),pid,np.int32))
        offsets += len(world)
        triangle_offset += len(tri)
    meta = dict(registry=registry, parts=parts, scene=src.name, scene_revision=args.revision,
                overrides=config, transparent_exclusions=sorted(set(excluded)))
    (args.out/"geometry.json").write_text(json.dumps(meta,ensure_ascii=False),encoding="utf-8")
    np.savez(args.out/"geometry.npz",xyz=np.concatenate(xyz),faces=np.concatenate(faces),
             colors=np.concatenate(colors),ids=np.concatenate(ids),part_ids=np.concatenate(part_ids))
    print("Exported",len(parts),"parts and",sum(map(len,faces)),"triangles",flush=True)


if __name__ == "__main__":
    main()
