from ultralytics import YOLO
import cv2
import time

# ===================== 【配置区域】修改这里 =====================
# 加载【静态量化后的Int8模型】
QUANT_MODEL_PATH = "./yolov8_static_quant/yolov8n_int8.onnx"
# 测试图片路径（自己的图片）
TEST_IMAGE_PATH = "test.jpg"
# 保存结果路径
SAVE_RESULT_PATH = "result.jpg"
# ==============================================================

def infer_static_quant_model():
    """加载静态量化模型，执行目标检测"""
    # 1. 加载量化模型
    model = YOLO(QUANT_MODEL_PATH, task="detect")
    
    # 2. 读取测试图片
    img = cv2.imread(TEST_IMAGE_PATH)
    if img is None:
        raise FileNotFoundError("测试图片不存在！")

    # 3. 推理（纯静态量化，0量化开销）
    start = time.time()
    results = model(img)  # 核心推理
    end = time.time()

    # 4. 输出结果
    print(f"✅ 推理耗时：{end-start:.3f}s")
    print(f"✅ 检测到目标：{len(results[0].boxes)} 个")
    
    # 5. 保存可视化结果
    annotated_img = results[0].plot()
    cv2.imwrite(SAVE_RESULT_PATH, annotated_img)
    print(f"✅ 检测结果已保存：{SAVE_RESULT_PATH}")

    # 打印检测框信息
    for box in results[0].boxes:
        cls_id = int(box.cls)
        conf = float(box.conf)
        cls_name = model.names[cls_id]
        print(f"类别：{cls_name} | 置信度：{conf:.2f}")

if __name__ == "__main__":
    infer_static_quant_model()