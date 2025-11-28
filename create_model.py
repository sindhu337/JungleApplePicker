import tensorflow as tf
import time
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

# Image Preprocessing
train_datagen = ImageDataGenerator(rescale=1/255)
test_datagen  = ImageDataGenerator(rescale=1/255)

train = train_datagen.flow_from_directory(
    "dataset/Train/",
    target_size=(128, 128),
    batch_size=32,
    class_mode='categorical'
)

test = test_datagen.flow_from_directory(
    "dataset/Test/",
    target_size=(128, 128),
    batch_size=32,
    class_mode='categorical'
)

# CNN Model
model = Sequential([
    Conv2D(32,(3,3),activation='relu',input_shape=(128,128,3)),
    MaxPooling2D(2,2),
    Conv2D(64,(3,3),activation='relu'),
    MaxPooling2D(2,2),
    Conv2D(128,(3,3),activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128,activation='relu'),
    Dropout(0.4),
    Dense(2,activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train Model
history = model.fit(train, validation_data=test, epochs=15)

# Save Model
model.save("apple_classifier.h5")
print("Model saved successfully!")

time.sleep(2)

# Convert to TFLite
h5model = tf.keras.models.load_model("apple_classifier.h5")

converter = tf.lite.TFLiteConverter.from_keras_model(h5model)
tflite_model = converter.convert()

with open("apple_classifier.tflite", "wb") as f:
    f.write(tflite_model)

print("Model converted → apple_classifier.tflite")
