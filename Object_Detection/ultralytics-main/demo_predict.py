from ultralytics import YOLO
yolo = YOLO("./yolov8n.pt", task="detect")
#results = yolo(source="ultralytics-main/ultralytics/assets/zidane.jpg", save=True)#图片检测,save=True会在当前目录下生成runs/detect/exp文件夹，里面保存检测结果
#results = yolo(source="screen")#实时检测
results = yolo(source=0)#摄像头检测