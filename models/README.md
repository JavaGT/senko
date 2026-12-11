# Model Links
- [Pyannote segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
- [Pyannote segmentation-3.0 CoreML version](https://huggingface.co/FluidInference/speaker-diarization-coreml)
- [CAM++](https://modelscope.cn/models/iic/speech_campplus_sv_zh_en_16k-common_advanced)
- CAM++ CoreML version: see `../tracing/coreml`
- CAM++ pre-compiled CoreML artifact (`camplusplus_batch16-<key>.mlmodelc`, shipped saved state, loaded in preference to compiling the `.mlpackage` at runtime; the `<key>` suffix is a content hash of the `.mlpackage`, so stale copies are ignored automatically). Regenerate after changing the `.mlpackage`:
  `python -c "from coremltools.models.utils import compile_model; from senko.diarizer import _coreml_cache_key; from senko import config; k=_coreml_cache_key(config.EMBEDDINGS_COREML_PATH); compile_model(config.EMBEDDINGS_COREML_PATH, f'{config.MODELS}/camplusplus_batch16-{k}.mlmodelc')"`
- CAM++ CUDA TorchScript JIT-traced version: see `../tracing/cuda`