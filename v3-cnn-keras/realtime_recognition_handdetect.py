import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp

# 🔹 تحميل النموذج المدرب
model = tf.keras.models.load_model("arabic_sign_model.h5")

# 🔹 تحميل أسماء التصنيفات
with open("class_labels.txt", "r") as f:
    class_labels = [line.strip() for line in f.readlines()]

# 🔹 إعداد MediaPipe لاكتشاف اليد
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.5
)

# 🔹 فتح الكاميرا
cap = cv2.VideoCapture(0)
print("🎬 Press 'Q' to quit.")

while True:
    success, frame = cap.read()
    if not success:
        break

    # عكس الصورة لتبدو طبيعية
    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape

    # تحويل الصورة لـ RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            # حساب الصندوق المحيط باليد
            x_coords = [lm.x for lm in hand_landmarks.landmark]
            y_coords = [lm.y for lm in hand_landmarks.landmark]
            xmin, xmax = int(min(x_coords) * w), int(max(x_coords) * w)
            ymin, ymax = int(min(y_coords) * h), int(max(y_coords) * h)

            # توسعة المنطقة شوية
            margin = 40
            xmin = max(0, xmin - margin)
            ymin = max(0, ymin - margin)
            xmax = min(w, xmax + margin)
            ymax = min(h, ymax + margin)

            # قص اليد فقط
            hand_img = frame[ymin:ymax, xmin:xmax]
            if hand_img.size == 0:
                continue

            # تجهيز الصورة للنموذج
            gray = cv2.cvtColor(hand_img, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (64, 64))
            normalized = resized / 255.0
            reshaped = np.reshape(normalized, (1, 64, 64, 1))

            prediction = model.predict(reshaped, verbose=0)
            index = np.argmax(prediction)
            confidence = prediction[0][index]
            label = class_labels[index]

            # عرض النتيجة على الإطار
            cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (0,255,0), 2)
            cv2.putText(frame, f"{label} ({confidence*100:.1f}%)", 
                        (xmin, ymin-10), cv2.FONT_HERSHEY_SIMPLEX, 
                        1, (255,255,255), 2)

            # رسم مفاصل اليد
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Arabic Sign Recognition (Auto Hand Detection)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
