import blenderproc as bproc
import sys
import argparse
import numpy as np
import bpy
import os
import random
import time
import warnings
from mathutils import Vector, Matrix
from math import acos
import math
import mathutils
from pathlib import Path

# 屏蔽 numpy subnormal 警告
warnings.filterwarnings("ignore")

parser = argparse.ArgumentParser()
parser.add_argument('model', nargs='?', default="/home/lh/code/syntheticdata/bolt/data/untitled.blend",
                    help="Path to the blend file")
parser.add_argument('hdr', nargs='?', default="/home/lh/code/syntheticdata/bolt/hdr",
                    help="Path to the HDR folder")
parser.add_argument('output_dir', nargs='?', default="/home/lh/code/syntheticdata/bolt/output",
                    help="Path to where the final files will be saved")

args = parser.parse_args()

world = bpy.context.scene.world
world.use_nodes = True
node_tree = world.node_tree

bproc.init()

##  Only Use GPU ####################################################################################
bpy.context.scene.render.engine = 'CYCLES'
bpy.context.scene.cycles.device = 'GPU'
bpy.context.preferences.addons['cycles'].preferences.compute_device_type = 'CUDA'
bpy.context.preferences.addons["cycles"].preferences.get_devices()
for d in bpy.context.preferences.addons["cycles"].preferences.devices:
    if d["name"] == '':
        d["use"] = 0
    else:
        d["use"] = 1
###############################################################################################

objs = bproc.loader.load_blend(args.model)

# 收集网格对象
mesh_objs = [obj for obj in objs if isinstance(obj, bproc.types.MeshObject)]
pallet_bproc = [obj for obj in mesh_objs if obj.get_name() == "Aset_industrial_hardware_S_wcljdbi_00_lod2.004"]

# 添加 category_id
for j, obj in enumerate(objs):
    obj.set_cp("category_id", j + 1)

# 加载HDR贴图
hdr_path = args.hdr
real_hdr_path = None

if os.path.exists(hdr_path):
    hdr_files = [f for f in os.listdir(hdr_path) if f.lower().endswith(('.hdr', '.exr'))]
    if hdr_files:
        selected_hdr = random.choice(hdr_files)
        real_hdr_path = os.path.join(hdr_path, selected_hdr)
        try:
            bproc.world.set_world_background_hdr_img(real_hdr_path, strength=1.0)
            print(f"✅ HDR: {selected_hdr}")
        except Exception as e:
            print(f"⚠️ HDR加载失败: {e}")
            real_hdr_path = None
    else:
        print("⚠️ 未找到HDR文件")
else:
    print(f"⚠️ HDR路径不存在: {hdr_path}")

# 灯光
lights_cfg = [
    ([-11, 22, 53], 100000),
    ([-6, 12, 5],   2000),
    ([-6, -6, 6],   7000),
    ([0, 2, 5],     2000),
    ([1, -6, 6],    2000),
    ([0, 10, 5],    2000),
    ([4, 8, 6],     2000),
    ([3, -6, 7],    2000),
    ([3, -6, 6],    2000),
    ([-8, 5, 7],    2000),
    ([0, 5, 7],     2000),
]
for loc, energy in lights_cfg:
    l = bproc.types.Light()
    l.set_type("POINT")
    l.set_location(loc)
    l.set_energy(energy)

for mat in bpy.data.materials:
    if not mat.use_nodes:
        mat.use_nodes = True

materials = bproc.material.collect_all()

num = 300
poi = np.array([35, 18, 148], dtype=float)

# POI 漂移 & 相机抖动
poi_drift = bproc.sampler.random_walk(total_length=num, dims=3, step_magnitude=0.001,
                                      window_size=5, interval=[-0.01, 0.01], distribution='uniform')
camera_shaking_rot_angle = bproc.sampler.random_walk(total_length=num, dims=1, step_magnitude=np.pi/32,
                                                     window_size=5, interval=[-np.pi/16, np.pi/16],
                                                     distribution='uniform', order=2)
camera_shaking_rot_axis = bproc.sampler.random_walk(total_length=num, dims=3, window_size=10, distribution='normal')
camera_shaking_rot_axis /= np.linalg.norm(camera_shaking_rot_axis, axis=1, keepdims=True)

# 随机球面采样相机位置
for i in range(num):
    theta = random.uniform(0, 2 * np.pi)          # 水平角：360°全覆盖
    phi = random.uniform(np.pi / 6, np.pi / 2)    # 俯仰角：30°~90°
    radius = random.uniform(80, 200)               # 随机远近

    location_cam = np.array([
        poi[0] + radius * np.sin(phi) * np.cos(theta),
        poi[1] + radius * np.sin(phi) * np.sin(theta),
        poi[2] + radius * np.cos(phi),
    ])

    rotation_matrix = bproc.camera.rotation_from_forward_vec(poi + poi_drift[i] - location_cam)
    R_rand = np.array(mathutils.Matrix.Rotation(camera_shaking_rot_angle[i], 3, camera_shaking_rot_axis[i]))
    rotation_matrix = R_rand @ rotation_matrix
    cam2world_matrix = bproc.math.build_transformation_mat(location_cam, rotation_matrix)
    bproc.camera.add_camera_pose(cam2world_matrix)

for obj in objs:
    if obj.blender_obj.type == 'MESH':
        bpy.context.view_layer.objects.active = obj.blender_obj
        obj.blender_obj.select_set(True)

# 激活输出
bproc.renderer.enable_depth_output(activate_antialiasing=False)
bproc.renderer.enable_normals_output()
bproc.renderer.enable_segmentation_output(map_by=["category_id", "instance", "name"])

data = bproc.renderer.render()

bproc.writer.write_bop(args.output_dir, pallet_bproc, data["depth"], data["colors"],color_file_format="JPEG",append_to_existing_output=True)

print(f"✅ 完成！共输出 {num} 张，保存至 {args.output_dir}")