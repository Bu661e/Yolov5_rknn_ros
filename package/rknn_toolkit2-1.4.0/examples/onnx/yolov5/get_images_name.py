import os
import sys

def write_filenames_to_file(source_folder, output_file, prefix):
    """
    将指定文件夹下的所有文件名按字母序排序后写入到另一个文件中，每个文件名占一行。
    如果文件夹或输出文件已存在，会报错并退出。

    :param source_folder: 要列出文件名的文件夹路径
    :param output_file: 输出文件的路径
    """
    try:
        # 检查文件夹是否存在
        if not os.path.exists(source_folder):
            print(f"错误：文件夹 {source_folder} 不存在")
            sys.exit(1)  # 报错并退出
        
        # 检查输出文件是否存在
        if os.path.exists(output_file):
            print(f"错误：输出文件 {output_file} 已存在。")
            sys.exit(1)  # 报错并退出
        else:
            output_dir = os.path.dirname(output_file)
            if output_dir and not os.path.exists(output_dir):
                os.makedirs(output_dir)  # 创建输出文件的目录
                print(f"输出文件的目录 {output_dir} 已创建。")

        # 获取指定文件夹下的所有文件名
        filenames = os.listdir(source_folder)
        # 按字母序对文件名进行排序
        filenames.sort()
        
        # 打开输出文件
        with open(output_file, 'w', encoding='utf-8') as f:
            # 遍历排序后的文件名并写入到输出文件中
            for filename in filenames:
                f.write(prefix + filename + '\n')
        
        print(f"文件名已按字母序排序并成功写入到 {output_file}")
    except Exception as e:
        print(f"发生错误：{e}")
        sys.exit(1)  # 报错并退出


# 示例用法
source_folder = '/home/bubble/project-Toolkit2/rknn-toolkit2-1.4.0/examples/onnx/yolov5/gazebo_images'  # 替换为你的文件夹路径
output_file = '/home/bubble/project-Toolkit2/rknn-toolkit2-1.4.0/examples/onnx/yolov5/gazebo_images.txt'  # 输出文件路径
prefix = './gazebo_images_640x640/'  # 替换为你需要的前缀
write_filenames_to_file(source_folder, output_file, prefix)