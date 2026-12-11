# Model Links
- [Pyannote segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
- [Pyannote segmentation-3.0 CoreML version](https://huggingface.co/FluidInference/speaker-diarization-coreml)
- [CAM++](https://modelscope.cn/models/iic/speech_campplus_sv_zh_en_16k-common_advanced)
- CAM++ CoreML version: see `../tracing/coreml`
- CAM++ pre-compiled CoreML artifact (`camplusplus_batch16.mlmodelc`): generated from the `.mlpackage` at wheel-build time by CMake (or via `../tracing/coreml/convert.py`); shipped on Apple wheels in preference to compiling the package at runtime.
- CAM++ CUDA TorchScript JIT-traced version: see `../tracing/cuda`