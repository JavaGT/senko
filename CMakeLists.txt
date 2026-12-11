cmake_minimum_required(VERSION 3.18)
project(senko LANGUAGES CXX)

# Set minimum macOS deployment target
set(CMAKE_OSX_DEPLOYMENT_TARGET "14.0")

# Set C++ standard
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find Python
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)

# libfbank_extractor
add_subdirectory(senko/fbank_extractor)

# libvad_coreml
if(APPLE)
    add_subdirectory(senko/vad_coreml)
endif()

# Only install in wheel builds (skip editable and sdist)
# Ship only the model files this platform executes.
if(SKBUILD_STATE STREQUAL "wheel")
    install(FILES models/README.md DESTINATION senko/models OPTIONAL)
    if(APPLE)
        install(DIRECTORY models/camplusplus_batch16.mlpackage models/pyannote_segmentation.mlmodelc DESTINATION senko/models)
        install(DIRECTORY models/camplusplus_batch16.mlmodelc DESTINATION senko/models OPTIONAL)
    else()
        install(FILES models/camplusplus_traced_cuda_optimized.pt DESTINATION senko/models)
        install(DIRECTORY models/speech_campplus_sv_zh_en_16k-common_advanced models/pyannote_segmentation_3.0 DESTINATION senko/models)
    endif()
endif()