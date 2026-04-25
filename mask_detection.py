import cv2
import time
from ultralytics import YOLO

# Load model
model = YOLO("best.pt")

# Kamera
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

prev_time = 0
frame_count = 0

# untuk smoothing (anti kedip)
last_boxes = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    # 🔥 skip frame biar FPS naik
    if frame_count % 2 != 0:
        continue

    # 🔥 prediksi (confidence tinggi biar tidak ngawur)
    results = model(frame, conf=0.8)

    new_boxes = []

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls = int(box.cls[0])
            conf = float(box.conf[0])

            # 🔥 filter ukuran kecil (anti noise)
            w = x2 - x1
            h = y2 - y1
            if w < 60 or h < 60:
                continue

            new_boxes.append((x1, y1, x2, y2, cls, conf))

    # 🔥 smoothing (anti kedip)
    if len(new_boxes) == 0:
        new_boxes = last_boxes
    else:
        last_boxes = new_boxes

    # 🔥 gambar box
    for (x1, y1, x2, y2, cls, conf) in new_boxes:
        label = model.names[cls]

        # warna custom
        if label == "no_mask":
            color = (0, 0, 255)  # merah
        else:
            color = (0, 255, 0)  # hijau

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        text = f"{label} {conf:.2f}"
        cv2.putText(frame, text, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # 🔥 hitung FPS
    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time

    cv2.putText(frame, f"FPS: {int(fps)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

    # 🔥 resize biar besar
    frame = cv2.resize(frame, (900, 700))

    cv2.imshow("Mask Detection (Press Q)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()