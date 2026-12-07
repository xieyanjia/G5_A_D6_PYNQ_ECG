#include "hello_ip.hpp"
#include <cstdint>
#include <limits>

void hello_ip(hls::stream<HelloWord>& input, hls::stream<HelloWord>& output,
              unsigned count) {
#pragma HLS INTERFACE axis port=input
#pragma HLS INTERFACE axis port=output
#pragma HLS INTERFACE s_axilite port=count bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    for (unsigned i = 0; i < count; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=1024
        const HelloWord source = input.read();
        const int32_t value = source.data.to_int();
        HelloWord result{};
        result.data = value == std::numeric_limits<int32_t>::max()
                          ? std::numeric_limits<int32_t>::min()
                          : value + 1;
        result.keep = 15;
        result.strb = 15;
        result.last = i + 1 == count;
        output.write(result);
    }
}
