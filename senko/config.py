import os
import platform
from pathlib import Path
import importlib.resources

DARWIN = platform.system() == 'Darwin'
WINDOWS = platform.system() == 'Windows'
if DARWIN:
    FBANK_LIB_FILENAME = 'libfbank_extractor.dylib'
elif WINDOWS:
    FBANK_LIB_FILENAME = 'fbank_extractor.pyd'
else:
    FBANK_LIB_FILENAME = 'libfbank_extractor.so'

# By default, we assume a standard installation where all data is located relative to the package's installed location
PACKAGE_DIR = importlib.resources.files('senko')
IS_DEV_MODE = not (PACKAGE_DIR / FBANK_LIB_FILENAME).exists()

if IS_DEV_MODE:
    # We are in an editable 'redirect' install. Find the project root by going up from this file's location.
    # senko/paths.py -> senko -> project_root
    project_root = Path(__file__).parent.parent

    # In development, compiled artifacts are in the build directory.
    BUILD_DIR = project_root / 'build'
    if not (BUILD_DIR / FBANK_LIB_FILENAME).exists():
        raise FileNotFoundError(
            f"Could not find '{FBANK_LIB_FILENAME}' in development build directory "
            f"('{BUILD_DIR}'). Please run 'uv pip install -e .' successfully."
        )

    # In development, the 'models' directory is at the project root.
    MODELS = project_root / 'models'
    # The compiled library is in the build directory.
    FBANK_LIB_PATH = str(BUILD_DIR / FBANK_LIB_FILENAME)
    VAD_COREML_LIB_PATH = str(BUILD_DIR / 'libvad_coreml.dylib')
    EMBEDDINGS_COREML_LIB_PATH = str(BUILD_DIR / 'libembeddings_coreml.dylib')
else:
    # In a standard installation, 'models' and the library are installed alongside the Python files
    MODELS = PACKAGE_DIR / 'models'
    FBANK_LIB_PATH = str(PACKAGE_DIR / FBANK_LIB_FILENAME)
    VAD_COREML_LIB_PATH = str(PACKAGE_DIR / 'libvad_coreml.dylib')
    EMBEDDINGS_COREML_LIB_PATH = str(PACKAGE_DIR / 'libembeddings_coreml.dylib')

# The YAML configuration files are always part of the source tree, so we can safely locate them relative to the package source path
CLUSTER = PACKAGE_DIR / 'cluster'
SPECTRAL_YAML = str(CLUSTER / 'conf' / 'spectral.yaml')
UMAP_HDBSCAN_YAML = str(CLUSTER / 'conf' / 'umap_hdbscan.yaml')

# Check if the primary models directory exists where we expect it
if not MODELS.exists():
    raise FileNotFoundError(
        f"The 'models' directory was not found at the expected location: {MODELS}"
    )

# Define final model paths based on the resolved 'MODELS' directory
PYANNOTE_SEGMENTATION_PT_MODEL_PATH = str(MODELS / 'pyannote_segmentation_3.0/pytorch_model.bin')
PYANNOTE_SEGMENTATION_COREML_MODEL_PATH = str(MODELS / 'pyannote_segmentation.mlmodelc')
EMBEDDINGS_JIT_CUDA_MODEL_PATH = str(MODELS / 'camplusplus_traced_cuda_optimized.pt')
EMBEDDINGS_PT_MODEL_PATH = str(MODELS / 'speech_campplus_sv_zh_en_16k-common_advanced/campplus_cn_en_common.pt')
EMBEDDINGS_COREML_PATH = str(MODELS / 'camplusplus_batch16.mlpackage')

# Numba compilation caching directory (~/.cache/senko/numba_cache)
# Setting the env var is cheap; importing numba itself (~0.2s) is deferred
# to ensure_numba_cache() so that `import senko` stays light. The njit
# cache patch only ever mattered for umap's JIT-compiled helpers, which
# are now imported lazily at first UMAP clustering call.
cache_dir = Path.home() / '.cache' / 'senko' / 'numba_cache'
cache_dir.mkdir(parents=True, exist_ok=True)
os.environ['NUMBA_CACHE_DIR'] = str(cache_dir)

_numba_cache_enabled = False

def ensure_numba_cache():
    """Import numba (once) and patch numba.njit to enable disk caching.

    Call this before importing umap so umap's njit-decorated functions
    load from ~/.cache/senko/numba_cache instead of recompiling.
    Idempotent.
    """
    global _numba_cache_enabled
    if _numba_cache_enabled:
        return
    import numba
    _original_njit = numba.njit
    def cached_njit(*args, **kwargs):
        kwargs['cache'] = True
        return _original_njit(*args, **kwargs)
    numba.njit = cached_njit
    _numba_cache_enabled = True

# Compiled CoreML cache (~/.cache/senko/coreml): coremltools recompiles
# .mlpackage models into a fresh temp dir on every MLModel() load (~4s).
# The diarizer compiles the embeddings .mlpackage once into a
# content-keyed .mlmodelc here and reuses it across processes.
COREML_CACHE_DIR = Path.home() / '.cache' / 'senko' / 'coreml'