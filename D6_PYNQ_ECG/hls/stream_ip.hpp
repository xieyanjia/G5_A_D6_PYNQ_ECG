#ifndef D6_STREAM_IP_HPP
#define D6_STREAM_IP_HPP

#include <ap_axi_sdata.h>
#include <hls_stream.h>

using ecg_word = ap_axis<32, 0, 0, 0>;

void qrs_axis(hls::stream<ecg_word>& input, hls::stream<ecg_word>& output,
              unsigned sample_count, bool reset_state);
void cnn_axis(hls::stream<ecg_word>& input, hls::stream<ecg_word>& output,
              unsigned beat_count);

#endif
