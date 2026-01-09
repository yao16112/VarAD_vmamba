import json
import os

# 你的数据集路径
path = '/new_mnt_2/ck/Dinomaly/datasets/MVTecAD/meta.json'

# 定义正确的字典数据
data = {
    "classes": {
        "bottle": "object",
        "cable": "object",
        "capsule": "object",
        "carpet": "texture",
        "grid": "texture",
        "hazelnut": "object",
        "leather": "texture",
        "metal_nut": "object",
        "pill": "object",
        "screw": "object",
        "tile": "texture",
        "toothbrush": "object",
        "transistor": "object",
        "wood": "texture",
        "zipper": "object"
    }
}

# 1. 写入文件
print(f"正在写入文件: {path}")
with open(path, 'w') as f:
    json.dump(data, f, indent=4)

# 2. 立即读取并验证
print("正在验证文件内容...")
with open(path, 'r') as f:
    loaded_data = json.load(f)

if "classes" in loaded_data:
    print("✅ 验证成功！文件包含 'classes' 键。")
    print("前5个类别:", list(loaded_data["classes"].keys())[:5])
else:
    print("❌ 验证失败！写入后依然缺少 'classes' 键。")