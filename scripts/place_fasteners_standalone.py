"""
place_100_fasteners.py
在Blender脚本编辑器里运行。
生成100个紧固件并吸附到铁塔表面：
  m12_bolt:  30个
  m8_screw:  30个
  m12_nut:   14个
  washer:    13个
  square_nut:13个
"""

import bpy
import random
import math
from mathutils import Vector

# ─────────────────────────────────────────────
# 配置
# ─────────────────────────────────────────────

TOWER_NAME = "tower"
SCALE = 6.0
SURFACE_OFFSET = 0.002 * SCALE
RANDOM_SEED = 123
HEIGHT_MIN = 0.05
HEIGHT_MAX = 0.85

# 每种紧固件数量：(模板对象名, 数量)
PLAN = [
    ("m12_bolt",   30),
    ("m8_screw",   30),
    ("m12_nut",    14),
    ("washer",     13),
    ("square_nut", 13),
]

# ─────────────────────────────────────────────
# 第一步：清除场景里已有的所有紧固件
# ─────────────────────────────────────────────

prefixes = [p for p, _ in PLAN]

def clear_existing_fasteners():
    to_delete = []
    for obj in bpy.data.objects:
        for p in prefixes:
            if obj.name == p or obj.name.startswith(p + "."):
                to_delete.append(obj)
                break
    for obj in to_delete:
        bpy.data.objects.remove(obj, do_unlink=True)
    print(f"清除了 {len(to_delete)} 个已有紧固件")

# ─────────────────────────────────────────────
# 第二步：从STL重新加载模板
# ─────────────────────────────────────────────

import os
MODEL_DIR = os.path.expanduser(
    "~/code/syntheticdata/SIBD_Project/data/models/obj"
)

STL_FILES = {
    "m12_bolt":   "m12_bolt.stl",
    "m8_screw":   "m8_screw.stl",
    "m12_nut":    "m12_nut.stl",
    "washer":     "washer.stl",
    "square_nut": "square_nut.stl",
}

MATERIALS = {
    "m12_bolt":   (0.8, 0.8, 0.8, 1.0, 0.3),   # R,G,B, Metallic, Roughness
    "m8_screw":   (0.1, 0.1, 0.1, 1.0, 0.5),
    "m12_nut":    (0.8, 0.8, 0.8, 1.0, 0.3),
    "washer":     (0.75,0.72,0.6, 1.0, 0.4),
    "square_nut": (0.15,0.15,0.15,1.0, 0.5),
}

def make_material(name, r, g, b, metallic, roughness):
    mat = bpy.data.materials.new(name=name + "_mat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["原理化BSDF"]
    bsdf.inputs["Base Color"].default_value = (r, g, b, 1)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    return mat

def load_templates():
    templates = {}
    for key, stl_file in STL_FILES.items():
        stl_path = os.path.join(MODEL_DIR, stl_file)
        bpy.ops.import_mesh.stl(filepath=stl_path)
        obj = bpy.context.selected_objects[0]
        obj.name = f"_tmpl_{key}"
        # 应用0.001缩放（mm→m），再乘SCALE
        obj.scale = (0.001 * SCALE, 0.001 * SCALE, 0.001 * SCALE)
        bpy.ops.object.transform_apply(scale=True)
        # 旋转：STL通常需要X轴+90度站立
        obj.rotation_euler[0] = math.pi / 2
        bpy.ops.object.transform_apply(rotation=True)
        # 材质
        r, g, b, met, rou = MATERIALS[key]
        mat = make_material(key, r, g, b, met, rou)
        obj.data.materials.clear()
        obj.data.materials.append(mat)
        # 隐藏模板
        obj.hide_render = True
        obj.hide_viewport = True
        templates[key] = obj
        print(f"  模板加载: {key}")
    return templates

# ─────────────────────────────────────────────
# 第三步：采样铁塔表面
# ─────────────────────────────────────────────

def get_tower_surface_points(tower, n_samples=3000):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    scene = bpy.context.scene

    bb_world = [tower.matrix_world @ Vector(v) for v in tower.bound_box]
    bb_min = Vector((min(v.x for v in bb_world), min(v.y for v in bb_world), min(v.z for v in bb_world)))
    bb_max = Vector((max(v.x for v in bb_world), max(v.y for v in bb_world), max(v.z for v in bb_world)))

    tower_height = bb_max.z - bb_min.z
    z_min = bb_min.z + tower_height * HEIGHT_MIN
    z_max = bb_min.z + tower_height * HEIGHT_MAX

    print(f"塔高度采样范围: {z_min:.3f}m ~ {z_max:.3f}m")

    results = []
    attempts = 0
    while len(results) < n_samples and attempts < n_samples * 30:
        attempts += 1
        angle = random.uniform(0, math.pi * 2)
        dz = random.uniform(-0.4, 0.4)
        direction = Vector((math.cos(angle), math.sin(angle), dz))
        direction.normalize()
        z = random.uniform(z_min, z_max)
        radius = max(bb_max.x - bb_min.x, bb_max.y - bb_min.y) * 2.5
        cx = (bb_min.x + bb_max.x) / 2
        cy = (bb_min.y + bb_max.y) / 2
        origin = Vector((cx - direction.x * radius, cy - direction.y * radius, z))
        hit, loc, normal, _, obj, _ = scene.ray_cast(depsgraph, origin=origin, direction=direction)
        if hit and obj is not None and obj.name.startswith(TOWER_NAME):
            results.append((Vector(loc), Vector(normal)))

    print(f"采样完成: {len(results)} 个表面点 (尝试 {attempts} 次)")
    return results

# ─────────────────────────────────────────────
# 第四步：放置紧固件
# ─────────────────────────────────────────────

def duplicate_and_place(template, pos, normal, name):
    # 复制模板
    new_obj = template.copy()
    new_obj.data = template.data.copy()
    new_obj.name = name
    bpy.context.collection.objects.link(new_obj)
    new_obj.hide_render = False
    new_obj.hide_viewport = False

    # 位置：沿法线偏移
    new_obj.location = pos + normal.normalized() * SURFACE_OFFSET

    # 朝向：Z轴对齐法线，再翻转180度（螺栓头贴面）
    up = Vector((0, 0, 1))
    n = normal.normalized()
    if abs(n.dot(up)) > 0.999:
        new_obj.rotation_euler = (math.pi, 0, random.uniform(0, math.pi * 2))
    else:
        rot_quat = up.rotation_difference(n)
        new_obj.rotation_euler = rot_quat.to_euler()
        new_obj.rotation_euler[0] += math.pi
        new_obj.rotation_euler[2] += random.uniform(0, math.pi * 2)

    return new_obj

# ─────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────

random.seed(RANDOM_SEED)

print("\n=== 开始生成100个紧固件 ===")

# 清除旧的
print("\n[1] 清除已有紧固件...")
clear_existing_fasteners()

# 检查铁塔
if TOWER_NAME not in bpy.data.objects:
    raise RuntimeError(f"找不到铁塔对象 '{TOWER_NAME}'，请检查场景")
tower = bpy.data.objects[TOWER_NAME]
print(f"[2] 找到铁塔: {tower.name}")

# 加载模板
print("\n[3] 加载紧固件模板...")
templates = load_templates()

# 采样表面
print("\n[4] 采样铁塔表面...")
total_needed = sum(n for _, n in PLAN)
surface_points = get_tower_surface_points(tower, n_samples=total_needed * 15)

if len(surface_points) < total_needed:
    raise RuntimeError(f"表面采样点不足({len(surface_points)} < {total_needed})")

chosen_points = random.sample(surface_points, total_needed)

# 放置
print(f"\n[5] 放置 {total_needed} 个紧固件...")
point_idx = 0
for key, count in PLAN:
    tmpl = templates[key]
    for i in range(count):
        pos, normal = chosen_points[point_idx]
        name = key if i == 0 else f"{key}.{i:03d}"
        duplicate_and_place(tmpl, pos, normal, name)
        point_idx += 1
    print(f"  {key}: {count}个 ✓")

# 删除模板
for tmpl in templates.values():
    bpy.data.objects.remove(tmpl, do_unlink=True)

bpy.context.view_layer.update()
print(f"\n=== 完成！共放置 {total_needed} 个紧固件 ===")
print("请查看视图效果，满意后 File → Save 保存场景。")