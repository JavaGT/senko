#pragma once

#include <memory>
#include <string>
#include <vector>
#include "feature_computer.h"

struct FbankResult {
    std::unique_ptr<float[]> features;
    size_t features_size = 0;
    std::vector<size_t> frames_per_subsegment;
    std::vector<size_t> subsegment_offsets;
};

class FbankExtractor {
public:
    FbankExtractor();
    ~FbankExtractor() = default;

    FbankResult extract_features(const std::string& wav_path, const std::vector<std::pair<float, float>>& subsegments);
    FbankResult extract_features_from_memory(const float* samples, size_t num_samples, const std::vector<std::pair<float, float>>& subsegments);

private:
    FeatureComputer feature_computer_;
};
