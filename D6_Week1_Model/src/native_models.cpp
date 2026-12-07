// CPU-only reference kernels. These functions never load an FPGA overlay.
#include <cstdint>
#include "float_weights.hpp"
#include "cnn_core.hpp"

static void float_beat(const float* input, const float* rr, float* logits) {
    float first[12][47];
    for (int out = 0; out < 12; ++out) {
        for (int t = 0; t < 47; ++t) {
            float maximum = 0.0f;
            for (int p = 0; p < 2; ++p) {
                float sum = kFB1[out];
                for (int k = 0; k < 9; ++k) {
                    const int at = 2 * (2 * t + p) + k - 4;
                    if (at >= 0 && at < 187) sum += input[at] * kFW1[out * 9 + k];
                }
                if (sum > maximum) maximum = sum;
            }
            first[out][t] = maximum;
        }
    }
    float second[16][23];
    for (int out = 0; out < 16; ++out) {
        for (int t = 0; t < 23; ++t) {
            float maximum = 0.0f;
            for (int p = 0; p < 2; ++p) {
                float sum = kFB2[out];
                for (int in = 0; in < 12; ++in) {
                    for (int k = 0; k < 5; ++k) {
                        const int at = 2 * t + p + k - 2;
                        if (at >= 0 && at < 47) sum += first[in][at] * kFW2[(out * 12 + in) * 5 + k];
                    }
                }
                if (sum > maximum) maximum = sum;
            }
            second[out][t] = maximum;
        }
    }
    for (int out = 0; out < 5; ++out) {
        float sum = kFB3[out];
        for (int in = 0; in < 16; ++in)
            for (int t = 0; t < 23; ++t)
                sum += second[in][t] * kFW3[out * 370 + in * 23 + t];
        for (int r = 0; r < 2; ++r) sum += rr[r] * kFW3[out * 370 + 368 + r];
        logits[out] = sum;
    }
}

extern "C" void classify_float(const float* inputs, const float* rr, int count, float* logits) {
    for (int i = 0; i < count; ++i) float_beat(inputs + 187 * i, rr + 2 * i, logits + 5 * i);
}

extern "C" void classify_qat(const int8_t* inputs, int count, int32_t* logits) {
    for (int i = 0; i < count; ++i) classify_beat(inputs + 189 * i, logits + 5 * i);
}
