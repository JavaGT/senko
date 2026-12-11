"""Python wrapper for the Swift CAM++ embeddings bridge (libembeddings_coreml).

Mirrors senko.vad_coreml.VADProcessorCoreML: a ctypes handle to a Swift
library that loads a compiled .mlmodelc and runs MLModel predictions.
This avoids importing coremltools (~0.7s) in every process that loads
the embeddings model on macOS.

The public surface intentionally mimics the coremltools model API used
by the diarizer: ``predict({"input_features": arr})`` returns
``{"embeddings": arr2}`` where arr2 is float32 ``(batch, 192)``.
The shipped model has a fixed input shape (16, 150, 80) and fixed
output width 192.
"""
import ctypes

import numpy as np

EMBEDDING_DIM = 192


class EmbeddingsProcessorCoreML:
    def __init__(self, lib_path, model_path):
        self.lib = ctypes.CDLL(lib_path)
        self.lib.emb_create.restype = ctypes.c_void_p
        self.lib.emb_create.argtypes = []
        self.lib.emb_load_model.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self.lib.emb_load_model.restype = ctypes.c_int32
        self.lib.emb_predict_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
        ]
        self.lib.emb_predict_batch.restype = ctypes.c_int32
        self.lib.emb_destroy.argtypes = [ctypes.c_void_p]
        self.lib.emb_destroy.restype = None

        self._handle = self.lib.emb_create()
        if not self._handle:
            raise RuntimeError("Failed to create embeddings processor")
        if not self.lib.emb_load_model(self._handle, str(model_path).encode("utf-8")):
            self.close()
            raise RuntimeError(f"Failed to load embeddings model from {model_path}")
        self.model_path = str(model_path)

    def predict(self, data):
        """coremltools-compatible predict: {"input_features": (B, F, D) float32} -> {"embeddings": (B, 192)}."""
        if self._handle is None:
            raise RuntimeError("EmbeddingsProcessorCoreML is closed")
        try:
            features = data["input_features"]
        except (TypeError, KeyError) as exc:
            raise ValueError("predict expects a dict with key 'input_features'") from exc
        arr = np.ascontiguousarray(features, dtype=np.float32)
        if arr.ndim != 3:
            raise ValueError(f"input_features must be 3-D (batch, frames, dim), got shape {arr.shape}")
        batch, frames, dim = arr.shape
        out = np.empty((batch, EMBEDDING_DIM), dtype=np.float32)
        rc = self.lib.emb_predict_batch(
            self._handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            batch, frames, dim,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(f"Embeddings prediction failed (code {rc}) for input shape {arr.shape}")
        return {"embeddings": out}

    def close(self):
        if getattr(self, "_handle", None):
            self.lib.emb_destroy(self._handle)
            self._handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
