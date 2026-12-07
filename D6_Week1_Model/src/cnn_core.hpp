#ifndef D6_CNN_CORE_HPP
#define D6_CNN_CORE_HPP

#include <cstdint>
#include "cnn_weights.hpp"

static int8_t rescale_relu(int32_t sum, int32_t multiplier) {
    if (sum <= 0) return 0;
    const int64_t rounded = (int64_t(sum) * multiplier + (1 << 23)) >> 24;
    return rounded >= 127 ? 127 : int8_t(rounded);
}

static void classify_beat(const int8_t input[189], int32_t logits[5]) {
    int8_t first[12][47];
    for (int out = 0; out < 12; ++out) {
        for (int t = 0; t < 47; ++t) {
            int8_t maximum = 0;
            for (int p = 0; p < 2; ++p) {
                int32_t sum = kB1[out];
                for (int k = 0; k < 9; ++k) {
                    const int at = 2 * (2 * t + p) + k - 4;
                    if (at >= 0 && at < 187) sum += int32_t(input[at]) * kW1[out * 9 + k];
                }
                const int8_t value = rescale_relu(sum, kM1);
                if (value > maximum) maximum = value;
            }
            first[out][t] = maximum;
        }
    }
    int8_t second[16][23];
    for (int out = 0; out < 16; ++out) {
        for (int t = 0; t < 23; ++t) {
            int8_t maximum = 0;
            for (int p = 0; p < 2; ++p) {
                int32_t sum = kB2[out];
                for (int in = 0; in < 12; ++in) {
                    for (int k = 0; k < 5; ++k) {
                        const int at = 2 * t + p + k - 2;
                        if (at >= 0 && at < 47) {
                            sum += int32_t(first[in][at]) * kW2[(out * 12 + in) * 5 + k];
                        }
                    }
                }
                const int8_t value = rescale_relu(sum, kM2);
                if (value > maximum) maximum = value;
            }
            second[out][t] = maximum;
        }
    }
    for (int out = 0; out < 5; ++out) {
        int32_t sum = kB3[out];
        for (int in = 0; in < 16; ++in) {
            for (int t = 0; t < 23; ++t) {
                sum += int32_t(second[in][t]) * kW3[out * 370 + in * 23 + t];
            }
        }
        for (int r = 0; r < 2; ++r) sum += int32_t(input[187 + r]) * kW3[out * 370 + 368 + r];
        logits[out] = sum;
    }
}

#endif
