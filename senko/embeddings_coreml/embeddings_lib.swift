/*
    Minimal Swift bridge for the CAM++ CoreML embeddings model.

    Mirrors the vad_coreml bridge pattern (C ABI via @_cdecl, opaque
    handle) so Python can load a compiled .mlmodelc and run batched
    inference without importing coremltools (~0.7s) per process.

    C ABI:
      void* emb_create()
      int   emb_load_model(void* handle, const char* model_path)   // 1 ok, 0 fail
      int   emb_predict_batch(void* handle,
                              const float* input,   // batch*frames*dim, row-major
                              int batch, int frames, int dim,
                              float* output)        // batch*192
             returns 0 ok; 1 no model; 2 missing output feature;
                     3 unexpected output shape; 4 prediction threw
      void  emb_destroy(void* handle)
*/

import Foundation
import CoreML
import Darwin

public final class EmbeddingsFeatureProvider: NSObject, MLFeatureProvider {
    private let features: [String: MLFeatureValue]

    public init(features: [String: MLFeatureValue]) {
        self.features = features
        super.init()
    }

    public var featureNames: Set<String> {
        Set(features.keys)
    }

    public func featureValue(for featureName: String) -> MLFeatureValue? {
        features[featureName]
    }
}

public final class EmbeddingsProcessor {
    private var model: MLModel?

    public init() {}

    public func loadModel(at path: String) -> Bool {
        do {
            let modelURL = URL(fileURLWithPath: path)
            let config = MLModelConfiguration()
            // Default compute units (.all: CPU+GPU+ANE), matching
            // coremltools' MLModel/CompiledMLModel defaults so results
            // are identical to the coremltools load path.
            self.model = try MLModel(contentsOf: modelURL, configuration: config)
            return true
        } catch {
            return false
        }
    }

    public func predictBatch(
        inputPtr: UnsafePointer<Float>,
        batch: Int,
        frames: Int,
        dim: Int,
        outputPtr: UnsafeMutablePointer<Float>
    ) -> Int32 {
        guard let model = model else { return 1 }
        guard batch > 0, frames > 0, dim > 0 else { return 4 }

        do {
            let shape: [NSNumber] = [NSNumber(value: batch), NSNumber(value: frames), NSNumber(value: dim)]
            let inputArray = try MLMultiArray(shape: shape, dataType: .float32)
            let destPtr = inputArray.dataPointer.assumingMemoryBound(to: Float.self)
            destPtr.update(from: inputPtr, count: batch * frames * dim)

            let provider = EmbeddingsFeatureProvider(features: [
                "input_features": MLFeatureValue(multiArray: inputArray)
            ])

            let output = try model.prediction(from: provider)
            guard let embeddings = output.featureValue(for: "embeddings")?.multiArrayValue else {
                return 2
            }

            let expectedCount = batch * 192
            guard embeddings.count == expectedCount else { return 3 }

            if embeddings.dataType == .float32 {
                let srcPtr = embeddings.dataPointer.assumingMemoryBound(to: Float.self)
                outputPtr.update(from: srcPtr, count: expectedCount)
            } else {
                // Generic fallback (e.g. float16 storage): convert per element.
                for i in 0..<embeddings.count {
                    outputPtr[i] = embeddings[i].floatValue
                }
            }

            return 0
        } catch {
            return 4
        }
    }
}

@_cdecl("emb_create")
public func emb_create() -> UnsafeMutableRawPointer {
    let processor = EmbeddingsProcessor()
    return Unmanaged.passRetained(processor).toOpaque()
}

@_cdecl("emb_load_model")
public func emb_load_model(_ processorPtr: UnsafeMutableRawPointer, _ modelPath: UnsafePointer<CChar>) -> Int32 {
    let processor = Unmanaged<EmbeddingsProcessor>.fromOpaque(processorPtr).takeUnretainedValue()
    let path = String(cString: modelPath)
    return processor.loadModel(at: path) ? 1 : 0
}

@_cdecl("emb_predict_batch")
public func emb_predict_batch(
    _ processorPtr: UnsafeMutableRawPointer,
    _ inputPtr: UnsafePointer<Float>,
    _ batch: Int32,
    _ frames: Int32,
    _ dim: Int32,
    _ outputPtr: UnsafeMutablePointer<Float>
) -> Int32 {
    let processor = Unmanaged<EmbeddingsProcessor>.fromOpaque(processorPtr).takeUnretainedValue()
    return processor.predictBatch(
        inputPtr: inputPtr,
        batch: Int(batch),
        frames: Int(frames),
        dim: Int(dim),
        outputPtr: outputPtr
    )
}

@_cdecl("emb_destroy")
public func emb_destroy(_ processorPtr: UnsafeMutableRawPointer) {
    _ = Unmanaged<EmbeddingsProcessor>.fromOpaque(processorPtr).takeRetainedValue()
}
