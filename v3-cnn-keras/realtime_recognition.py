import cv2
import numpy as np
import tensorflow as tf

# 🔹 تحميل النموذج المدرب
model = tf.keras.models.load_model("arabic_sign_model.h5")

# 🔹 تحميل أسماء التصنيفات (نفس ترتيب التدريب)
with open("class_labels.txt", "r") as f:
    class_labels = [line.strip() for line in f.readlines()]

# 🔹 فتح الكاميرا
cap = cv2.VideoCapture(0)

print("🎬 Press 'Q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 🔸 تحديد منطقة ROI (مكان اليد)
    x, y, w, h = 100, 100, 300, 300
    roi = frame[y:y+h, x:x+w]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (64, 64))
    normalized = resized / 255.0
    reshaped = np.reshape(normalized, (1, 64, 64, 1))

    prediction = model.predict(reshaped, verbose=0)
    index = np.argmax(prediction)
    confidence = prediction[0][index]
    label = class_labels[index]

    # 🔹 عرض النتيجة
    text = f"{label} ({confidence*100:.1f}%)"
    cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
    cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

    cv2.imshow("Arabic Sign Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
