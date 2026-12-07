#include "hello_ip.hpp"
#include <cstddef>
#include <cstdint>
#include <cstdio>

template<std::size_t N>
static bool check(const int32_t (&values)[N], const int32_t (&expected)[N]) {
    hls::stream<HelloWord> input, output;
    for (std::size_t i = 0; i < N; ++i) {
        HelloWord item{};
        item.data = values[i];
        item.keep = item.strb = 15;
        item.last = i + 1 == N;
        input.write(item);
    }
    hello_ip(input, output, N);
    for (std::size_t i = 0; i < N; ++i) {
        if (output.empty()) return false;
        const HelloWord item = output.read();
        if (item.data.to_int() != expected[i] || item.keep != 15 || item.strb != 15 ||
            bool(item.last) != (i + 1 == N)) {
            std::fprintf(stderr, "Data or packet flags differ at word %zu\n", i);
            return false;
        }
    }
    return output.empty();
}

int main() {
    const int32_t data[] = {0, 7, -1, -8, INT32_MAX, INT32_MIN};
    const int32_t expected[] = {1, 8, 0, -7, INT32_MIN, INT32_MIN + 1};
    const int32_t one[] = {41};
    const int32_t one_expected[] = {42};
    const bool success = check(data, expected) && check(one, one_expected);
    std::printf("HELLO IP: %s\n", success ? "PASS" : "FAIL");
    return success ? 0 : 1;
}
