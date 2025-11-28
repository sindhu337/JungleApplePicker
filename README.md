# Apple Picker Game + ML

A Pygame-based apple picker where a TensorFlow Lite CNN classifies collected apples as fresh or rotten in real time.

## How the CNN Was Trained
- **Data loader:** `tensorflow.keras.preprocessing.image.ImageDataGenerator` with `rescale=1/255` for train and test. Expected directory layout:
  - `dataset/Train/freshapples/…`, `dataset/Train/rottenapples/…`
  - `dataset/Test/freshapples/…`, `dataset/Test/rottenapples/…`
- **Model architecture:** Defined in `create_model.py` using `Sequential`:
  - `Conv2D(32, 3x3)` → `MaxPooling2D`
  - `Conv2D(64, 3x3)` → `MaxPooling2D`
  - `Conv2D(128, 3x3)` → `MaxPooling2D`
  - `Flatten` → `Dense(128, relu)` → `Dropout(0.4)` → `Dense(2, softmax)`
- **Compile & fit:** `optimizer='adam'`, `loss='categorical_crossentropy'`, `metrics=['accuracy']`, trained for `epochs=15` with validation on the test generator.
- **Export:** Saves Keras model (`apple_classifier.h5`) then converts to TensorFlow Lite (`apple_classifier.tflite`). The game consumes the `.tflite` file.

To (re)train and convert:
```powershell
# From the project root
python .\create_model.py
```
Ensure the dataset folders exist and contain labeled images.

## How Prediction Is Integrated Into the Game
- **Classifier:** Implemented in `ml_analysis.py` as `AppleClassifier` using `tf.lite.Interpreter`.
  - Automatically locates a `.tflite` file under `.` or `assets/` or `assets/models/`.
  - Infers input image size from the model's input tensor shape.
- **Image preprocessing:** On collision, the apple sprite surface is resized to the model size and converted via `pygame.surfarray.array3d`, normalized to `[0,1]`, and cast to the model's expected dtype.
- **Invocation:** `main.py` calls `classify_surface(hit.image)` when the player collects an apple. The classifier returns `(is_good: bool, confidence: float)` where labels map to `['freshapples', 'rottenapples']`.
- **Gameplay effects:**
  - Fresh apples increment the good counter, play a positive sound, and show a green message with confidence.
  - Rotten apples increment the bad counter, play a negative sound, show a red message, and briefly shake the screen.
- **Assets used:** Apple sprites are loaded from `assets/freshapples/` and `assets/rottenapples/`. A font `assets/ByteBounce.ttf` is used for HUD text. Sounds under `assets/sounds/` are optional.

## Requirements
Core dependencies (see `requirements.txt`):
- `tensorflow`, `keras`, `numpy`, `pillow`, `opencv-python`, `matplotlib`, `pygame`

On Windows, ensure a compatible Python version for TensorFlow (e.g., a recent 3.x supported by your installed TensorFlow build).

## How to Run
1. **Create and activate a virtual environment (PowerShell):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
2. **Install dependencies:**
```powershell
pip install -r .\requirements.txt
```
3. **Verify the model file exists:** `apple_classifier.tflite` should be in the project root (or `assets/` / `assets/models/`). If missing, run `create_model.py` with a prepared dataset.
4. **Start the game:**
```powershell
python .\main.py
```

## Project Structure
```
apple_classifier.tflite        # TFLite model used by the game
create_model.py                # Trains CNN and converts to TFLite
main.py                        # Pygame game; integrates ML at pickup time
ml_analysis.py                 # TFLite classifier and helpers
requirements.txt               # Python dependencies
assets/
  freshapples/                 # Images used for fresh apple sprites
  rottenapples/                # Images used for rotten apple sprites
  sounds/                      # Optional sound effects
  ByteBounce.ttf               # Font used in HUD (optional)
```

## Notes
- The classifier currently returns `True` for fresh apples when the top class is `freshapples` with confidence `∈ [0,1]`. If the model outputs logits, `ml_analysis.py` applies softmax.
- `AppleClassifier.available()` is `True` when initialized successfully; if no `.tflite` is found, initialization raises a `RuntimeError`.
- If audio fails to initialize, the game continues without sound.
