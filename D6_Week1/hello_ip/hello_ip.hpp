#ifndef D6_HELLO_IP_HPP
#define D6_HELLO_IP_HPP

#include <ap_axi_sdata.h>
#include <hls_stream.h>

using HelloWord = ap_axis<32, 0, 0, 0>;

void hello_ip(hls::stream<HelloWord>& input, hls::stream<HelloWord>& output,
              unsigned count);

#endif
