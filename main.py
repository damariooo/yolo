from fastapi import FastAPI, File, UploadFile, Form
import numpy as np
import cv2
import os
from datetime import datetime
import pytz
import mysql.connector
from ultralytics import YOLO
import json

app = FastAPI()

BASE_PATH = os.path.abspath(r"C:\laragon\www\smart_coop\storage\app\public")
DETECTIONS_FOLDER = os.path.join(BASE_PATH, "detections")

os.makedirs(DETECTIONS_FOLDER, exist_ok=True)

print("SAVE DIR:", DETECTIONS_FOLDER)
print("BASE PATH EXIST:", os.path.exists(BASE_PATH))
print("DETECTIONS PATH EXIST:", os.path.exists(DETECTIONS_FOLDER))

model = YOLO("best.pt")

def connect_db():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="",
        database="smart_coop"
    )

@app.post("/detect")
async def detect(
    file: UploadFile = File(...),
    kandang_id: int = Form(...),
    device_id: int = Form(...)
):
    jakarta = pytz.timezone('Asia/Jakarta')
    now_ts = datetime.now(jakarta) 
    try:
        contents = await file.read()

        print("=== REQUEST MASUK ===")
        print("File size:", len(contents))
        print("Kandang:", kandang_id)
        print("Device:", device_id)

        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            return {"status": "error", "message": "Gagal decode gambar"}

        results = model(img, conf=0.25)

        objects = []
        boxes_data = []

        LABEL_MAP = {
            "0": "ayam",  
        }

        for r in results:
            if r.boxes is None:
                continue

            for box in r.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                label = model.names[cls]

                label = LABEL_MAP.get(label, label)

                xyxy = box.xyxy[0].tolist()

                objects.append({
                    "label": label,
                    "confidence": conf
                })

                boxes_data.append({
                    "label": label,
                    "confidence": conf,
                    "box": xyxy
                })

        if len(objects) == 0:
            objects.append({
                "label": "tidak_ada",
                "confidence": 0
            })

        confidence = max([obj["confidence"] for obj in objects]) if objects else 0
        print("OBJECTS:", objects)

        annotated = results[0].plot() if len(results) > 0 else img

        filename = f"{now_ts.strftime('%Y%m%d_%H%M%S')}.jpg"
        filepath = os.path.join(DETECTIONS_FOLDER, filename)

        success = cv2.imwrite(filepath, annotated)

        print("SAVE PATH:", filepath)
        print("SAVE SUCCESS:", success)

        if not success:
            return {"status": "error", "message": "Gagal simpan gambar"}

        image_path = f"detections/{filename}"

        db = connect_db()
        cursor = db.cursor()

        sql = """
        INSERT INTO deteksis 
        (kandang_id, device_id, objects, confidence, is_valid, image, boxes, created_at, updated_at)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
        """

        val = (
        kandang_id,
        device_id,
        json.dumps(objects),  
        confidence,
        True if confidence > 0.5 else False,
        image_path,
        json.dumps(boxes_data),
        now_ts,
        now_ts
    )

        cursor.execute(sql, val)
        db.commit()

        cursor.close()
        db.close()

        print("=== DATA BERHASIL DISIMPAN ===")

        return {
            "status": "success",
            "object": objects,
            "confidence": confidence,
            "image": image_path
        }

    except Exception as e:
        print("ERROR:", str(e))
        return {"status": "error", "message": str(e)}