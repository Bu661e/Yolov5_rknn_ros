import os
from PIL import Image

def resize_images(source_folder, output_folder, size=(640, 640)):
    """
    将指定文件夹下的所有图片调整为指定尺寸，并保存到输出文件夹中。

    :param source_folder: 包含图片的源文件夹路径
    :param output_folder: 输出调整大小后的图片的文件夹路径
    :param size: 目标尺寸，默认为 (640, 640)
    """
    # 检查源文件夹是否存在
    if not os.path.exists(source_folder):
        print(f"错误：源文件夹 {source_folder} 不存在。")
        return

    # 创建输出文件夹（如果不存在）
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"输出文件夹 {output_folder} 已创建。")

    # 遍历源文件夹中的所有文件
    for filename in os.listdir(source_folder):
        file_path = os.path.join(source_folder, filename)
        
        # 检查文件是否是图片
        if os.path.isfile(file_path) and filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
            try:
                # 打开图片
                with Image.open(file_path) as img:
                    # 调整图片大小
                    resized_img = img.resize(size, Image.Resampling.LANCZOS)  # 使用新的缩放选项
                    # 保存调整大小后的图片到输出文件夹
                    output_path = os.path.join(output_folder, filename)
                    resized_img.save(output_path)
            except Exception as e:
                print(f"处理图片 {filename} 时发生错误：{e}")
    
    print(f"所有图片已调整大小并保存到 {output_folder}。")

# 示例用法
source_folder = '/home/bubble/project-Toolkit2/rknn-toolkit2-1.4.0/examples/onnx/yolov5/gazebo_images'  # 替换为你的源文件夹路径
output_folder = '/home/bubble/project-Toolkit2/rknn-toolkit2-1.4.0/examples/onnx/yolov5/gazebo_images_640x640'  # 替换为你的输出文件夹路径
resize_images(source_folder, output_folder)