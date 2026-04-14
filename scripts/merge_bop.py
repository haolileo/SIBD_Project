"""
merge_bop.py
合并多个BOP格式输出文件夹为一个完整数据集
用法：python scripts/merge_bop.py
"""

import os
import shutil
import json
import re
from pathlib import Path

BASE_DIR = os.path.expanduser("~/code/syntheticdata/SIBD_Project")

# 输入文件夹列表（按顺序合并）
INPUT_DIRS = [
    os.path.join(BASE_DIR, "output/tower_scene"),
    os.path.join(BASE_DIR, "output/tower_scene1"),
    os.path.join(BASE_DIR, "output/tower_scene2"),
    os.path.join(BASE_DIR, "output/tower_scene3"),
]

# 输出文件夹
OUTPUT_DIR = os.path.join(BASE_DIR, "output/towerbolt_dataset")

# ─────────────────────────────────────────────

def get_chunks(scene_dir):
    """获取train_pbr下所有chunk文件夹，按编号排序"""
    train_pbr = os.path.join(scene_dir, "train_pbr")
    if not os.path.exists(train_pbr):
        print(f"警告：找不到 {train_pbr}")
        return []
    chunks = sorted([
        d for d in os.listdir(train_pbr)
        if os.path.isdir(os.path.join(train_pbr, d))
    ])
    return [os.path.join(train_pbr, c) for c in chunks]


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def save_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def merge():
    output_train_pbr = os.path.join(OUTPUT_DIR, "train_pbr")
    os.makedirs(output_train_pbr, exist_ok=True)

    # 复制camera.json（用第一个）
    for input_dir in INPUT_DIRS:
        cam_src = os.path.join(input_dir, "camera.json")
        if os.path.exists(cam_src):
            shutil.copy(cam_src, os.path.join(OUTPUT_DIR, "camera.json"))
            print(f"复制 camera.json 从 {input_dir}")
            break

    global_chunk_idx = 0
    total_frames = 0

    for input_dir in INPUT_DIRS:
        chunks = get_chunks(input_dir)
        print(f"\n处理 {input_dir}，找到 {len(chunks)} 个chunk")

        for chunk_path in chunks:
            # 新的chunk编号
            new_chunk_name = f"{global_chunk_idx:06d}"
            new_chunk_path = os.path.join(output_train_pbr, new_chunk_name)
            os.makedirs(new_chunk_path, exist_ok=True)

            # 复制子文件夹：rgb, depth, mask, mask_visib
            for subdir in ["rgb", "depth", "mask", "mask_visib"]:
                src = os.path.join(chunk_path, subdir)
                dst = os.path.join(new_chunk_path, subdir)
                if os.path.exists(src):
                    shutil.copytree(src, dst)

            # 复制JSON文件
            for json_file in ["scene_camera.json", "scene_gt.json", "scene_gt_info.json"]:
                src = os.path.join(chunk_path, json_file)
                dst = os.path.join(new_chunk_path, json_file)
                if os.path.exists(src):
                    shutil.copy(src, dst)

            # 统计帧数
            rgb_dir = os.path.join(new_chunk_path, "rgb")
            if os.path.exists(rgb_dir):
                n_frames = len([f for f in os.listdir(rgb_dir) if f.endswith(('.jpg', '.png'))])
                total_frames += n_frames
                print(f"  chunk {new_chunk_name}: {n_frames} 帧")

            global_chunk_idx += 1

    # 合并coco_annotations.json（如果存在）
    all_coco = None
    img_id_offset = 0
    ann_id_offset = 0

    for input_dir in INPUT_DIRS:
        coco_path = os.path.join(input_dir, "train_pbr", "coco_annotations.json")
        if not os.path.exists(coco_path):
            continue
        coco = load_json(coco_path)
        if all_coco is None:
            all_coco = coco
            img_id_offset = max(img["id"] for img in coco["images"]) + 1
            ann_id_offset = max((ann["id"] for ann in coco["annotations"]), default=0) + 1
        else:
            for img in coco["images"]:
                img["id"] += img_id_offset
                all_coco["images"].append(img)
            for ann in coco["annotations"]:
                ann["id"] += ann_id_offset
                ann["image_id"] += img_id_offset
                all_coco["annotations"].append(ann)
            img_id_offset += max(img["id"] for img in coco["images"]) + 1
            ann_id_offset += max((ann["id"] for ann in coco["annotations"]), default=0) + 1

    if all_coco:
        save_json(os.path.join(output_train_pbr, "coco_annotations.json"), all_coco)
        print(f"\ncoco_annotations.json 合并完成")

    print(f"\n=== 合并完成 ===")
    print(f"共 {global_chunk_idx} 个chunk，{total_frames} 帧")
    print(f"输出至: {OUTPUT_DIR}")


if __name__ == "__main__":
    merge()