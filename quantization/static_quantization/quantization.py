from ultralytics import YOLO
import torch

# ===================== 【配置区域】修改这里 =====================
# 1. 原始YOLOv8模型（支持n/s/m/l/x，默认v8n）
MODEL_PATH = "yolov8n.pt"  
# 2. 校准数据集（用自己的数据集路径 或 官方coco128）
CALIB_DATA = "coco128"  # 自动下载，也可写本地路径: "./my_dataset/images"
# 3. 量化后模型保存路径
QUANT_SAVE_DIR = "./yolov8_static_quant"
# ==============================================================

def yolov8_static_quantization():
    """
    YOLOv8 Int8 静态量化（CV标准方案）
    核心：离线校准 → 固化Scale/ZP → 永久量化模型
    """
    # 1. 加载原始YOLOv8模型
    model = YOLO(MODEL_PATH)
    
    # 2. 导出ONNX + 执行【静态量化】（核心API）
    # 官方封装好的CV静态量化，无需手动计算Scale
    model.export(
        format="onnx",          # 导出为ONNX（工业部署标准）
        imgsz=640,              # 输入尺寸
        int8=True,              # ✅ 开启Int8静态量化
        data=CALIB_DATA,        # 校准数据集（静态量化必需）
        simplify=True,          # 模型优化
        device=0 if torch.cuda.is_available() else "cpu",
        save_dir=QUANT_SAVE_DIR
    )

    print("="*80)
    print("✅ YOLOv8 静态量化完成！")
    print(f"✅ 量化模型保存路径：{QUANT_SAVE_DIR}")
    print("✅ 模型类型：Int8 静态量化（固化参数，永久使用）")
    print("="*80)

if __name__ == "__main__":
    yolov8_static_quantization()