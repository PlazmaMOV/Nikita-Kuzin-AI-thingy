from flask import Flask, render_template, request, jsonify, send_file
from ultralytics import YOLO
from report import create_excel_report
import os
import cv2
import json
import time
from datetime import datetime

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
RESULT_FOLDER = "static/results"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["RESULT_FOLDER"] = RESULT_FOLDER

model = YOLO("yolov8n.pt")

FOOD_CLASSES = [
    "bottle", "wine glass", "cup", "bowl",
    "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza",
    "donut", "cake"
]

FULLNESS_THRESHOLDS = {
    "empty": 5,        # < 5%  -> холодильник пуст
    "low": 20,         # < 20% -> заполнен слабо
    "medium": 45,      # < 45% -> заполнен наполовину
}


def classify_fullness(coverage_percent, object_count):
    """Определяет уровень заполненности холодильника по площади,
    занятой обнаруженными продуктами, и по их количеству."""
    if object_count == 0 or coverage_percent < FULLNESS_THRESHOLDS["empty"]:
        return "Пуст"
    elif coverage_percent < FULLNESS_THRESHOLDS["low"]:
        return "Заполнен слабо"
    elif coverage_percent < FULLNESS_THRESHOLDS["medium"]:
        return "Заполнен наполовину"
    else:
        return "Заполнен полностью"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/process", methods=["POST"])
def process_image():
    if "image" not in request.files:
        return jsonify({"error": "Файл не найден"})

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Файл не выбран"})

    upload_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(upload_path)

    img = cv2.imread(upload_path)
    img_height, img_width = img.shape[:2]
    frame_area = img_width * img_height

    start_time = time.time()
    results = model(img)
    processing_time = round(time.time() - start_time, 3)

    product_count = 0
    occupied_area = 0
    detected_items = {}

    for box in results[0].boxes:
        class_id = int(box.cls[0])
        class_name = model.names[class_id]

        if class_name in FOOD_CLASSES:
            product_count += 1
            detected_items[class_name] = detected_items.get(class_name, 0) + 1

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            occupied_area += max(0, x2 - x1) * max(0, y2 - y1)

    coverage_percent = round((occupied_area / frame_area) * 100, 2) if frame_area else 0
    fullness_level = classify_fullness(coverage_percent, product_count)

    output_img = results[0].plot()
    result_filename = "result.jpg"
    result_path = os.path.join(app.config["RESULT_FOLDER"], result_filename)
    cv2.imwrite(result_path, output_img)

    history_record = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "filename": file.filename,
        "count": product_count,
        "coverage_percent": coverage_percent,
        "fullness_level": fullness_level,
        "detected_items": detected_items,
        "processing_time": processing_time,
        "model": "YOLOv8n",
        "result_image": "/" + result_path
    }

    if os.path.exists("history.json"):
        with open("history.json", "r", encoding="utf-8") as f:
            history = json.load(f)
    else:
        history = []

    history.append(history_record)

    with open("history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=4)

    return jsonify({
        "message": "Обработка завершена",
        "count": product_count,
        "coverage_percent": coverage_percent,
        "fullness_level": fullness_level,
        "detected_items": detected_items,
        "processing_time": processing_time,
        "model": "YOLOv8n",
        "result_image": "/" + result_path
    })


@app.route("/export")
def export_excel():
    create_excel_report()
    return send_file(
        "history.xlsx",
        as_attachment=True
    )


if __name__ == "__main__":
    app.run(debug=True)
