# Install required packages (run only once)
!pip install tensorflow==2.14.0 numpy==1.25.0 Pillow==10.0.0

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
import os

# =========================
# ⚙️ PARAMETERS
# =========================
IMAGE_SIZE = 256
BATCH_SIZE = 32
EPOCHS = 5  # Colab me demo ke liye kam rakh sakte ho
DATASET_PATH = "/content/drive/MyDrive/PlantVillage"  # Upload your unzipped dataset here

# =========================
# 📂 LOAD DATASET
# =========================
dataset = tf.keras.preprocessing.image_dataset_from_directory(
    DATASET_PATH,
    shuffle=True,
    image_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE
)

class_names = dataset.class_names
print("Classes:", class_names)

# =========================
# 🔀 TRAIN / VALIDATION SPLIT
# =========================
dataset_size = len(dataset)
train_size = int(0.8 * dataset_size)
val_size = int(0.1 * dataset_size)

train_ds = dataset.take(train_size)
val_ds = dataset.skip(train_size).take(val_size)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# =========================
# 🧠 BUILD CNN MODEL
# =========================
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.1)
])

model = models.Sequential([
    layers.Rescaling(1./255, input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3)),
    data_augmentation,
    layers.Conv2D(32, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(len(class_names), activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# =========================
# 🚀 TRAIN MODEL
# =========================
history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)
model.save("plant_disease_cnn.h5")
print("✅ Model saved as plant_disease_cnn.h5")

# =========================
# 🔍 PREDICT A NEW IMAGE
# =========================
# Upload your leaf image to Colab first
from google.colab import files
uploaded = files.upload()  # choose a single leaf image file

for fn in uploaded.keys():
    img = Image.open(fn).resize((IMAGE_SIZE, IMAGE_SIZE))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    prediction = model.predict(img_array)
    predicted_class = class_names[np.argmax(prediction)]
    confidence = np.max(prediction) * 100

    print(f"🌱 Predicted Disease: {predicted_class}")
    print(f"📊 Confidence: {confidence:.2f}%")
