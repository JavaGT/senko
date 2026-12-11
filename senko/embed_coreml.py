import ctypes

import numpy as np


class EmbeddingsProcessorCoreML:
    """CAM++ embeddings via the Swift CoreML bridge (compiled .mlmodelc).

    Same predict() surface the diarizer uses for coremltools models:
    predict({'input_features': x}) -> {'embeddings': y} for x of shape
    (16, 150, 80) float32 and y of shape (16, 192) float32.
    """

    def __init__(self, lib_path, model_path):
        self.lib = ctypes.CDLL(lib_path)
        self.lib.emb_create.restype = ctypes.c_void_p
        self.lib.emb_load_model.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self.lib.emb_load_model.restype = ctypes.c_int32
        self.lib.emb_predict_batch16.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        self.lib.emb_predict_batch16.restype = ctypes.c_int32
        self.lib.emb_destroy.argtypes = [ctypes.c_void_p]

        self.processor = self.lib.emb_create()
        if not self.processor:
            raise RuntimeError("Failed to create embeddings processor")
        if not self.lib.emb_load_model(self.processor, model_path.encode("utf-8")):
            raise RuntimeError(f"Failed to load embeddings model from {model_path}")

    def predict_into(self, input_features, out):
        x = np.ascontiguousarray(input_features, dtype=np.float32)
        if x.shape != (16, 150, 80):
            raise ValueError(f"Expected input shape (16, 150, 80), got {x.shape}")
        if out.shape != (16, 192) or out.dtype != np.float32 or not out.flags.c_contiguous:
            raise ValueError(f"Expected contiguous float32 output shape (16, 192), got {out.shape} {out.dtype}")
        if not self.lib.emb_predict_batch16(
            self.processor,
            x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ):
            raise RuntimeError("CoreML embeddings predict failed")

    def predict(self, features):
        out = np.empty((16, 192), dtype=np.float32)
        self.predict_into(features["input_features"], out)
        return {"embeddings": out}

    def __del__(self):
        if hasattr(self, "processor") and self.processor:
            self.lib.emb_destroy(self.processor)
            self.processor = None
