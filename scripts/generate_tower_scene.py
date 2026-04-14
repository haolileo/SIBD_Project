import blenderproc as bproc
import bpy
import numpy as np
import random
import math
import os
import mathutils
from mathutils import Vector

# ─────────────────────────────────────────────
# 路径配置
# ─────────────────────────────────────────────
BASE_DIR   = os.path.expanduser("~/code/syntheticdata/SIBD_Project")
BLEND_FILE = os.path.join(BASE_DIR, "data/outdoor.blend")
HDR_DIR    = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "output/tower_scene1")

HDR_FILES = [
    os.path.join(HDR_DIR, "overcast_soil_4k.hdr"),
    os.path.join(HDR_DIR, "plains_sunset_4k.hdr"),
    os.path.join(HDR_DIR, "sunflowers_4k.hdr"),
]

# 紧固件名字前缀 → category_id
CATEGORY_MAP = {
    "tower":       0,
    "m12_bolt":    1,
    "m12_nut":     2,
    "m8_screw":    3,
    "washer":      4,
    "square_nut":  5,
}

NUM_FRAMES = 300

# 相机距离紧固件的范围（米，和场景单位一致）
CAM_DIST_MIN = 0.5
CAM_DIST_MAX = 1.5

# 渲染分辨率
RES_X = 640
RES_Y = 480

# ─────────────────────────────────────────────
# 初始化
# ─────────────────────────────────────────────
bproc.init()
bpy.context.scene.cycles.tile_size = 256
bpy.context.scene.render.threads_mode = 'AUTO'
bpy.context.scene.render.engine = 'CYCLES'
bpy.context.scene.cycles.device = 'GPU'
bpy.context.preferences.addons['cycles'].preferences.compute_device_type = 'CUDA'
bpy.context.preferences.addons["cycles"].preferences.get_devices()
for d in bpy.context.preferences.addons["cycles"].preferences.devices:
    d["use"] = 1

bpy.context.scene.render.resolution_x = RES_X
bpy.context.scene.render.resolution_y = RES_Y

# ─────────────────────────────────────────────
# 加载场景
# ─────────────────────────────────────────────
print(f"加载场景: {BLEND_FILE}")
objs = bproc.loader.load_blend(BLEND_FILE)
mesh_objs = [obj for obj in objs if isinstance(obj, bproc.types.MeshObject)]

print(f"加载了 {len(mesh_objs)} 个网格对象")

# 设置 category_id
for obj in mesh_objs:
    name = obj.get_name()
    cat_id = 0
    for prefix, cid in CATEGORY_MAP.items():
        if name == prefix or name.startswith(prefix + "."):
            cat_id = cid
            break
    obj.set_cp("category_id", cat_id)

# 收集紧固件对象（用于BOP writer和相机采样）
fastener_prefixes = ["m12_bolt", "m12_nut", "m8_screw", "washer", "square_nut"]
fastener_objs = []
for obj in mesh_objs:
    name = obj.get_name()
    for prefix in fastener_prefixes:
        if name == prefix or name.startswith(prefix + "."):
            fastener_objs.append(obj)
            break

print(f"找到 {len(fastener_objs)} 个紧固件对象")

# 收集BOP输出用的对象（不含塔）
bop_objs = fastener_objs

# ─────────────────────────────────────────────
# HDR背景（固定用第一个，跑完300张再换）
# ─────────────────────────────────────────────
hdr_file = HDR_FILES[1]
if os.path.exists(hdr_file):
    bproc.world.set_world_background_hdr_img(hdr_file, strength=1.0)
    print(f"HDR: {os.path.basename(hdr_file)}")
else:
    print(f"警告：HDR文件不存在 {hdr_file}")

# ─────────────────────────────────────────────
# 灯光
# ─────────────────────────────────────────────
light = bproc.types.Light()
light.set_type("SUN")
light.set_energy(3)
light.set_rotation_euler([math.radians(45), 0, math.radians(45)])

# ─────────────────────────────────────────────
# 相机采样：每帧随机选一个紧固件作为POI
# ─────────────────────────────────────────────
bproc.camera.set_resolution(RES_X, RES_Y)

random.seed(42)
np.random.seed(42)

print(f"开始采样 {NUM_FRAMES} 个相机位置...")

for i in range(NUM_FRAMES):
    # 随机选一个紧固件作为拍摄中心
    target_obj = random.choice(fastener_objs)
    blender_obj = target_obj.blender_obj

    # 获取紧固件世界坐标中心
    bb_world = [blender_obj.matrix_world @ Vector(v) for v in blender_obj.bound_box]
    poi = np.array([
        sum(v.x for v in bb_world) / 8,
        sum(v.y for v in bb_world) / 8,
        sum(v.z for v in bb_world) / 8,
    ])

    # 半球采样相机位置（从上方各角度拍摄，避免从下方拍）
    theta = random.uniform(0, 2 * math.pi)
    phi   = random.uniform(math.pi / 6, math.pi * 5 / 12)  # 30°~75° 俯仰
    dist  = random.uniform(CAM_DIST_MIN, CAM_DIST_MAX)

    cam_location = poi + dist * np.array([
        math.sin(phi) * math.cos(theta),
        math.sin(phi) * math.sin(theta),
        math.cos(phi),
    ])

    # 相机朝向紧固件中心，加轻微抖动
    poi_jitter = poi + np.random.uniform(-0.02, 0.02, 3)
    rotation_matrix = bproc.camera.rotation_from_forward_vec(
        poi_jitter - cam_location,
        inplane_rot=random.uniform(-math.pi/12, math.pi/12)
    )

    cam2world = bproc.math.build_transformation_mat(cam_location, rotation_matrix)
    bproc.camera.add_camera_pose(cam2world)

    if (i + 1) % 50 == 0:
        print(f"  相机采样进度: {i+1}/{NUM_FRAMES}")

# ─────────────────────────────────────────────
# 渲染设置
# ─────────────────────────────────────────────
bproc.renderer.set_max_amount_of_samples(128)  # RTX3090可以适当提高
bproc.renderer.enable_depth_output(activate_antialiasing=False)
bproc.renderer.enable_segmentation_output(map_by=["category_id", "instance", "name"])

# ─────────────────────────────────────────────
# 渲染
# ─────────────────────────────────────────────
print("开始渲染...")
data = bproc.renderer.render()

# 调试：看segmap里有什么值
import numpy as np
seg = data["instance_segmaps"][0]
print(f"segmap shape: {seg.shape}")
print(f"segmap unique values: {np.unique(seg)}")
print(f"segmap dtype: {seg.dtype}")

# ─────────────────────────────────────────────
# 输出BOP格式
# ─────────────────────────────────────────────
os.makedirs(OUTPUT_DIR, exist_ok=True)

bproc.writer.write_bop(
    OUTPUT_DIR,
    target_objects=bop_objs,
    depth_scale=0.1,
    depths=data["depth"],
    colors=data["colors"],
    color_file_format="JPEG",
    annotation_unit="m",
    append_to_existing_output=True,
)

print(f"\n完成！共渲染 {NUM_FRAMES} 张，输出至: {OUTPUT_DIR}")