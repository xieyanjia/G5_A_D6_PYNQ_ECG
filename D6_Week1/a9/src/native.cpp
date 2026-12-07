#include "qrs_core.hpp"

extern "C" int detect_qrs(const int16_t* signal, int count, int32_t* peaks) {
    QrsDetector detector;
    detector.reset();
    int found = 0;
    for (int i = 0; i < count; ++i) {
        const int peak = detector.step(signal[i]);
        if (peak >= 0) peaks[found++] = peak;
    }
    return found;
}
