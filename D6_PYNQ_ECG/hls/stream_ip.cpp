#include "stream_ip.hpp"
#include "cnn_core.hpp"
#include "qrs_core.hpp"

static void write_word(hls::stream<ecg_word>& output, int32_t data, bool last) {
    ecg_word word{};
    word.data = data;
    word.keep = 15;
    word.strb = 15;
    word.last = last;
    output.write(word);
}

void qrs_axis(hls::stream<ecg_word>& input, hls::stream<ecg_word>& output,
              unsigned sample_count, bool reset_state) {
#pragma HLS INTERFACE axis port=input
#pragma HLS INTERFACE axis port=output
#pragma HLS INTERFACE s_axilite port=sample_count bundle=control
#pragma HLS INTERFACE s_axilite port=reset_state bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    static QrsDetector detector;
    if (reset_state) detector.reset();
    for (unsigned i = 0; i < sample_count; ++i) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=3600
        const ecg_word word = input.read();
        const int peak = detector.step(int16_t(word.data.to_int()));
        write_word(output, peak, i + 1 == sample_count);
    }
}

void cnn_axis(hls::stream<ecg_word>& input, hls::stream<ecg_word>& output,
              unsigned beat_count) {
#pragma HLS INTERFACE axis port=input
#pragma HLS INTERFACE axis port=output
#pragma HLS INTERFACE s_axilite port=beat_count bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    for (unsigned beat = 0; beat < beat_count; ++beat) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=16
        int8_t samples[189];
        int32_t logits[5];
        for (int i = 0; i < 189; ++i) {
            const ecg_word word = input.read();
            samples[i] = int8_t(word.data.to_int());
        }
        classify_beat(samples, logits);
        for (int i = 0; i < 5; ++i) {
            write_word(output, logits[i], beat + 1 == beat_count && i == 4);
        }
    }
}
