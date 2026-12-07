#include "stream_ip.hpp"
#include "test_vectors.hpp"
#include <cstdio>

static void send(hls::stream<ecg_word>& stream, int32_t value, bool last) {
    ecg_word word{};
    word.data = value;
    word.keep = 15;
    word.strb = 15;
    word.last = last;
    stream.write(word);
}

static bool test_qrs() {
    hls::stream<ecg_word> in, out;
    int peak_count = 0;
    for (int offset = 0; offset < kTestSampleCount;) {
        const int length = kTestSampleCount - offset < 1024 ? kTestSampleCount - offset : 1024;
        for (int i = 0; i < length; ++i) send(in, kTestEcg[offset + i], i + 1 == length);
        qrs_axis(in, out, length, offset == 0);
        for (int i = 0; i < length; ++i) {
            if (out.empty()) return false;
            const ecg_word result = out.read();
            if (bool(result.last) != (i + 1 == length)) return false;
            if (result.data.to_int() >= 0) {
                if (peak_count >= kTestPeakCount || result.data.to_int() != kTestPeaks[peak_count]) return false;
                ++peak_count;
            }
        }
        if (!out.empty()) return false;
        offset += length;
    }
    return peak_count == kTestPeakCount;
}

static bool test_cnn() {
    hls::stream<ecg_word> in, out;
    for (int i = 0; i < 189 * kTestBeatCount; ++i) {
        send(in, kTestBeats[i], i + 1 == 189 * kTestBeatCount);
    }
    cnn_axis(in, out, kTestBeatCount);
    for (int i = 0; i < 5 * kTestBeatCount; ++i) {
        if (out.empty()) return false;
        const ecg_word result = out.read();
        if (result.data.to_int() != kTestLogits[i] || bool(result.last) != (i + 1 == 5 * kTestBeatCount)) {
            return false;
        }
    }
    return out.empty();
}

int main() {
    const bool qrs = test_qrs();
    const bool cnn = test_cnn();
    std::printf("QRS chunked stream: %s\nCNN batch stream: %s\n",
                qrs ? "PASS" : "FAIL", cnn ? "PASS" : "FAIL");
    return qrs && cnn ? 0 : 1;
}
