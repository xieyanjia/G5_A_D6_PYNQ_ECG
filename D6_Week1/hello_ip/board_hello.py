"""PYNQ-Z2 smoke test after the Week 1 bitstream and HWH have been built."""
from pathlib import Path
from time import monotonic, sleep

import numpy as np


def run():
    from pynq import Overlay, allocate

    here = Path(__file__).resolve().parent
    bit = here / "hello.bit"
    if not bit.exists() or not bit.with_suffix(".hwh").exists():
        raise SystemExit("Put hello.bit and hello.hwh in this directory.")
    overlay = Overlay(str(bit))
    dma = overlay.axi_dma_0
    ip = overlay.hello_ip_0

    # Ensure that Address Editor/HWH exported the AXI-Lite count register.
    if not hasattr(ip.register_map, "count"):
        raise SystemExit(f"HLS count register not found. Check HWH and IP version.\n{ip.register_map}")
    values = np.array([0, 7, -1, -8, 2147483647, -2147483648], dtype=np.int32)
    expected = np.array([1, 8, 0, -7, -2147483648, -2147483647], dtype=np.int32)
    with allocate(shape=values.shape, dtype=np.int32) as source, \
            allocate(shape=values.shape, dtype=np.int32) as result:
        source[:] = values
        ip.register_map.count = int(len(values))
        dma.recvchannel.transfer(result)
        dma.sendchannel.transfer(source)
        ip.write(0, 1)
        deadline = monotonic() + 3
        while not (dma.recvchannel.idle and dma.sendchannel.idle):
            if monotonic() >= deadline:
                dma.sendchannel.stop()
                dma.recvchannel.stop()
                raise TimeoutError("DMA timeout. Check clock/reset, stream wiring and TLAST.")
            sleep(0.001)
        dma.sendchannel.wait()
        dma.recvchannel.wait()
        np.testing.assert_array_equal(result, expected)
        print(f"input  = {values.tolist()}\noutput = {result.tolist()}\nPYNQ hello-IP: PASS")


if __name__ == "__main__":
    run()
