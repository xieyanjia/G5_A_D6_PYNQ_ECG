#include "cnn_core.hpp"

extern "C" void classify_beats(const int8_t* beats, int count, int32_t* logits) {
    for (int i = 0; i < count; ++i) classify_beat(beats + 189 * i, logits + 5 * i);
}
