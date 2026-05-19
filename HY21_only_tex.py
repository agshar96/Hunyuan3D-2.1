import sys
sys.path.insert(0, './hy3dshape')
sys.path.insert(0, './hy3dpaint')

import os
from PIL import Image
from hy3dshape.rembg import BackgroundRemover
from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
import os
import shutil
from textureGenPipeline import Hunyuan3DPaintPipeline, Hunyuan3DPaintConfig

try:
    from torchvision_fix import apply_fix
    apply_fix()
except ImportError:
    print("Warning: torchvision_fix module not found, proceeding without compatibility fix")                                      
except Exception as e:
    print(f"Warning: Failed to apply torchvision fix: {e}")

import argparse
parser = argparse.ArgumentParser(description="3D Shape and Texture Generation")
parser.add_argument('--input_mesh_dir', type=str, required=True, help='Directory containing input mesh objs')
parser.add_argument('--input_dir', type=str, required=True, help='Directory containing input images')
parser.add_argument('--output_dir', type=str, required=True, help='Directory to save output meshes')
parser.add_argument('--extension', type=str, default='png', help='Image file extension (default: png)')
args = parser.parse_args()

# paint
max_num_view = 6  # can be 6 to 9
resolution = 512 # can be 768 or 512
conf = Hunyuan3DPaintConfig(max_num_view, resolution)
conf.realesrgan_ckpt_path = "hy3dpaint/ckpt/RealESRGAN_x4plus.pth"
conf.multiview_cfg_path = "hy3dpaint/cfgs/hunyuan-paint-pbr.yaml"
conf.custom_pipeline = "hy3dpaint/hunyuanpaintpbr"
paint_pipeline = Hunyuan3DPaintPipeline(conf)

output_dir = args.output_dir
os.makedirs(output_dir, exist_ok=True)

for file in os.listdir(args.input_mesh_dir): # os.listdir(image_base_path):
    if not file.endswith('.obj'):
        continue

    file_name = file.split('.')[0]
    print(f"Processing mesh {file_name}")

    image_path = f"{args.input_dir}/{file_name}.{args.extension}"
    if not os.path.exists(image_path):
        print(f"Image {file_name}.{args.extension} not found, skipping.")
        continue
    image = Image.open(image_path).convert("RGB")

    output_mesh_path = f'{output_dir}/{file_name}.glb'
    if os.path.exists(output_mesh_path):
        print(f"Output mesh {output_mesh_path} already exists, skipping.")
        continue

    output_mesh_path = paint_pipeline(
        mesh_path = f"{args.input_mesh_dir}/{file_name}.obj",
        image_path = image_path,
        output_mesh_path = output_mesh_path
    )
    print(f"Processed mesh {file_name} and saved to {output_mesh_path}")

    os.remove(f'{output_dir}/{file_name}.jpg')
    os.remove(f'{output_dir}/{file_name}.mtl')
    os.remove(f'{output_dir}/{file_name}_metallic.jpg')
    os.remove(f'{output_dir}/{file_name}_roughness.jpg')
