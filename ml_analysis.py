import os
from typing import Optional, Tuple, List
import numpy as np
import tensorflow as tf

CLASS_NAMES = ["freshapples", "rottenapples"]


class AppleClassifier:

    def __init__(self, search_dirs: Optional[List[str]] = None):
        if search_dirs is None:
            search_dirs = ['.', 'assets', os.path.join('assets', 'models')]
        self.model_path = self._find_tflite(search_dirs)
        if not self.model_path:
            raise RuntimeError(
                "TFLite model (.tflite) not found in search directories.")
        self.interpreter = tf.lite.Interpreter(model_path=self.model_path)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        shape = self.input_details[0]['shape']
        if len(shape) != 4:
            raise RuntimeError(
                f"Unexpected input shape {shape} for TFLite model")
        self.image_size = int(shape[1])

    def _find_tflite(self, search_dirs: List[str]) -> Optional[str]:
        for d in search_dirs:
            if not os.path.isdir(d):
                continue
            for root, _dirs, files in os.walk(d):
                for f in files:
                    if f.lower().endswith('.tflite'):
                        return os.path.join(root, f)
        return None

    def available(self) -> bool:
        return True

    def classify_surface(self, surface) -> Tuple[bool, float]:
        import pygame
        scaled = pygame.transform.smoothscale(
            surface, (self.image_size, self.image_size))
        arr = pygame.surfarray.array3d(scaled).swapaxes(
            0, 1).astype('float32') / 255.0
        arr = np.expand_dims(arr, 0)
        expected_dtype = self.input_details[0]['dtype']
        arr = arr.astype(expected_dtype)
        self.interpreter.set_tensor(self.input_details[0]['index'], arr)
        self.interpreter.invoke()
        output = self.interpreter.get_tensor(
            self.output_details[0]['index'])[0]

        if output.ndim == 1 and output.size >= 2:
            s = float(np.sum(output))
            mn = float(np.min(output))
            mx = float(np.max(output))
            if mn >= -1e-6 and mx <= 1.0001 and abs(s - 1.0) < 1e-3:
                probs = output.astype(float)
            else:

                shifted = output - np.max(output)
                exps = np.exp(shifted)
                probs = exps / np.sum(exps)
        else:
            flat = output.reshape(-1)
            shifted = flat - np.max(flat)
            exps = np.exp(shifted)
            probs = exps / np.sum(exps)
        idx = int(np.argmax(probs))
        label = CLASS_NAMES[idx] if idx < len(CLASS_NAMES) else str(idx)
        confidence = float(probs[idx])
        is_good = label == "freshapples"
        return is_good, confidence


_classifier_instance: Optional[AppleClassifier] = None


def get_classifier() -> AppleClassifier:
    global _classifier_instance
    if _classifier_instance is None:
        _classifier_instance = AppleClassifier()
    return _classifier_instance


def classify_surface(surface) -> Tuple[bool, float]:
    return get_classifier().classify_surface(surface)


def gather_apple_image_paths() -> List[str]:
    paths = []
    for sub in ['freshapples', 'rottenapples']:
        base = os.path.join('assets', sub)
        if os.path.isdir(base):
            for f in os.listdir(base):
                if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                    paths.append(os.path.join(base, f))
    return paths
