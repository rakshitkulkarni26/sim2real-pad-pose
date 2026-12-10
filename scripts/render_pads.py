import blenderproc as bproc  # noqa: I001  (BlenderProc must be imported first)

"""Render random scenes of the landing pad with BlenderProc.

Run (in Ubuntu, from the project folder, after ``padpose synth prepare``):

    blenderproc run scripts/render_pads.py outputs/synth/setup/setup.json outputs/synth/hdf5 --scenes 50

This script runs inside Blender's own Python. It only *builds and renders* scenes;
where things go is decided by ``padpose.scene_sampling`` (plain numpy, unit-tested).
Each view becomes one ``.hdf5`` file with: colors (RGB), depth (metres),
category_id_segmaps (1 = pad sheet, 0 = everything else) and meta (JSON with
K, camera pose and pad pose, in OpenCV convention).
"""

import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from padpose.scene_sampling import sample_scene  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("setup", type=Path, help="setup.json written by 'padpose synth prepare'")
ap.add_argument("out", type=Path, help="folder for the .hdf5 files (appended to)")
ap.add_argument("--scenes", type=int, default=10)
ap.add_argument("--first-scene", type=int, default=0, help="scene index to start at (to resume a run)")
args = ap.parse_args()

setup = json.loads(args.setup.read_text())
cfg = setup["render"]
W, H = setup["width"], setup["height"]
K = np.array(setup["K"])
ground_photos = [Path(p) for p in setup.get("ground_photos", [])]
args.out.mkdir(parents=True, exist_ok=True)

bproc.init()
bproc.camera.set_intrinsics_from_K_matrix(K, W, H)
bproc.renderer.set_max_amount_of_samples(cfg["samples"])
bproc.renderer.set_output_format(view_transform=cfg.get("view_transform", "Standard"))
bproc.renderer.enable_depth_output(activate_antialiasing=False)
bproc.renderer.enable_segmentation_output(map_by=["category_id"], default_values={"category_id": 0})


def plain_material(name, rgb, roughness):
    mat = bproc.material.create(name)
    mat.set_principled_shader_value("Base Color", [*rgb, 1.0])
    mat.set_principled_shader_value("Roughness", roughness)
    return mat


def ground_material(g):
    """Random procedural pattern (randomization) or one of your photos (realism)."""
    if g["photo"] and ground_photos:
        mat = bproc.material.create_material_from_texture(
            ground_photos[g["photo_index"] % len(ground_photos)], "ground"
        )
        # tile the photo: scale the texture coordinates
        tex = mat.get_the_one_node_with_type("TexImage")
        coord, mapping = mat.new_node("ShaderNodeTexCoord"), mat.new_node("ShaderNodeMapping")
        mapping.inputs["Scale"].default_value = (g["photo_tiles"], g["photo_tiles"], 1.0)
        mat.link(coord.outputs["UV"], mapping.inputs["Vector"])
        mat.link(mapping.outputs["Vector"], tex.inputs["Vector"])
        mat.set_principled_shader_value("Roughness", g["roughness"])
        return mat
    mat = plain_material("ground", g["color_a"], g["roughness"])
    node_type, out = {
        "noise": ("ShaderNodeTexNoise", "Fac"),
        "voronoi": ("ShaderNodeTexVoronoi", "Distance"),
        "checker": ("ShaderNodeTexChecker", "Fac"),
        "wave": ("ShaderNodeTexWave", "Fac"),
    }[g["pattern"]]
    tex = mat.new_node(node_type)
    tex.inputs["Scale"].default_value = g["noise_scale"]
    if "Detail" in tex.inputs:
        tex.inputs["Detail"].default_value = min(g["noise_detail"], 15.0)
    ramp = mat.new_node("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*g["color_a"], 1.0)
    ramp.color_ramp.elements[1].color = (*g["color_b"], 1.0)
    mat.link(tex.outputs[out], ramp.inputs["Fac"])
    mat.link(ramp.outputs["Color"], mat.get_the_one_node_with_type("BsdfPrincipled").inputs["Base Color"])
    return mat


def build(scene):
    bproc.clean_up()  # remove last scene's objects and camera poses (renderer settings stay)

    ground = bproc.object.create_primitive("PLANE", scale=[cfg["ground"]["size_m"] / 2] * 3)
    ground.replace_materials(ground_material(scene["ground"]))
    ground.set_cp("category_id", 0)

    # the A3 sheet: a 2x2 m plane scaled to 0.42 x 0.297 m, texture = pad without tags
    w, h = setup["sheet_m"]
    pad = bproc.object.create_primitive("PLANE")
    pad.set_local2world_mat(np.array(scene["pad2world"]))
    pad.set_scale([w / 2, h / 2, 1.0])  # set_local2world_mat overwrites scale: set it again
    paper = bproc.material.create_material_from_texture(setup["texture"], "pad")
    paper.set_principled_shader_value("Roughness", scene["paper_roughness"])
    pad.replace_materials(paper)
    pad.set_cp("category_id", 1)

    for i, d in enumerate(scene["distractors"]):
        obj = bproc.object.create_primitive(d["shape"], scale=[d["size"] / 2] * 3)
        obj.set_location(d["location"])
        obj.set_rotation_euler([0.0, 0.0, d["rotation_z"]])
        obj.replace_materials(plain_material(f"distractor{i}", d["color"], d["roughness"]))
        obj.set_cp("category_id", 0)

    s = scene["sun"]
    sun = bproc.types.Light(light_type="SUN", name="sun")
    sun.set_energy(s["strength"])
    sun.set_color(s["color"])
    sun.set_rotation_euler([np.radians(90 - s["elevation_deg"]), 0.0, np.radians(s["azimuth_deg"])])
    bpy.context.scene.view_settings.exposure = scene["exposure"]
    a = scene["ambient"]
    bproc.renderer.set_world_background(a["color"], strength=a["strength"])
    p = scene["point_light"]
    if p["on"]:
        lamp = bproc.types.Light(light_type="POINT", name="lamp")
        lamp.set_location(p["location"])
        lamp.set_energy(p["energy"])

    # Segmentation works through Blender's "object index" pass. BlenderProc numbers the objects
    # only when enable_segmentation_output() is called, i.e. before this scene existed, so every
    # new object would get index 0 (= background) and the mask would be empty. Number them here.
    for k, obj in enumerate(bproc.object.get_all_mesh_objects()):
        obj.blender_obj.pass_index = k + 1

    for v in scene["views"]:
        cam2world_blender = bproc.math.change_source_coordinate_frame_of_transformation_matrix(
            np.array(v["cam2world_cv"]), ["X", "-Y", "-Z"]
        )
        bproc.camera.add_camera_pose(cam2world_blender)


for i in range(args.first_scene, args.first_scene + args.scenes):
    rng = np.random.default_rng([cfg["seed"], i])  # scene i is always the same scene
    scene = sample_scene(rng, cfg)
    build(scene)
    data = bproc.renderer.render()
    data["meta"] = [
        np.bytes_(
            json.dumps(
                {
                    "scene": i,
                    "view": j,
                    "K": K.tolist(),
                    "width": W,
                    "height": H,
                    "cam2world_cv": v["cam2world_cv"],
                    "pad2world": scene["pad2world"],
                    "distance_m": v["distance_m"],
                    "tilt_deg": v["tilt_deg"],
                    "ground": "photo" if scene["ground"]["photo"] and ground_photos else "procedural",
                    "n_distractors": len(scene["distractors"]),
                }
            )
        )
        for j, v in enumerate(scene["views"])
    ]
    bproc.writer.write_hdf5(str(args.out), data, append_to_existing_output=True)
    print(f"scene {i} done ({len(scene['views'])} views)", flush=True)
