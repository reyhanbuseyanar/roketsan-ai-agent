import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# Ayarlar
DATA_DIR = "Dataset"

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 10


# Veri setini eğitim ve validation olarak ayır
train_ds = keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)


# Sınıfları al
class_names = train_ds.class_names

print("Sınıflar:", class_names)


# Veri yüklemeyi hızlandır
train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.prefetch(tf.data.AUTOTUNE)


# Veri artırma
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.1)
])


# Önceden eğitilmiş MobileNetV2 modelini yükle
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)


# MobileNetV2 katmanlarını dondur
base_model.trainable = False


# Yeni model
inputs = keras.Input(shape=(224, 224, 3))

x = data_augmentation(inputs)
x = preprocess_input(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.2)(x)

outputs = layers.Dense(len(class_names), activation="softmax")(x)

model = keras.Model(inputs, outputs)


# Modeli derle
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# Model yapısını göster
model.summary()


# Modeli eğit
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)


# Validation sonucu
loss, accuracy = model.evaluate(val_ds)

print(f"Validation Accuracy: %{accuracy * 100:.2f}")


# Modeli kaydet
model.save("vehicle_classifier.keras")


# Test görüntüsünü yükle
TEST_IMAGE = "test.jpg"
image = keras.utils.load_img(TEST_IMAGE, target_size=IMG_SIZE)
image = keras.utils.img_to_array(image)
image = np.expand_dims(image, axis=0)


# Tahmin yap
prediction = model.predict(image)

predicted_index = np.argmax(prediction)
confidence = np.max(prediction)


# Sonucu göster
print("Tahmin:", class_names[predicted_index])
print(f"Güven: %{confidence * 100:.2f}")