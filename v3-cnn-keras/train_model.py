import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
import matplotlib.pyplot as plt
import os

# 🔹 مسار قاعدة البيانات
data_dir = "ArASL_Database"

# 🔹 إعداد مولد البيانات (مع تقسيم Train / Validation)
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_generator = datagen.flow_from_directory(
    data_dir,
    target_size=(64, 64),
    color_mode='grayscale',
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

val_generator = datagen.flow_from_directory(
    data_dir,
    target_size=(64, 64),
    color_mode='grayscale',
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)

# 🔹 بناء نموذج CNN
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(64, 64, 1)),
    MaxPooling2D((2,2)),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D((2,2)),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D((2,2)),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(train_generator.num_classes, activation='softmax')
])

# 🔹 تجميع النموذج
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# 🔹 تدريب النموذج
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=25
)

# 🔹 حفظ النموذج
model.save("arabic_sign_model.h5")

# 🔹 حفظ أسماء التصنيفات
with open("class_labels.txt", "w") as f:
    for label in train_generator.class_indices.keys():
        f.write(label + "\n")

# 🔹 عرض منحنيات الأداء
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.legend()
plt.title("Model Accuracy")
plt.show()

print("✅ Model trained and saved successfully as arabic_sign_model.h5")
