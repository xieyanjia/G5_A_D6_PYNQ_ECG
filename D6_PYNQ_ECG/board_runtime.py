"""PYNQ-side verification. Needs the two synthesized IP and their DMA wiring."""
from pathlib import Path
from time import monotonic, sleep

import numpy as np

from beat_window import c_input, rr_features, usable, window_batch
from integer_cnn import pack_inputs


def _exchange(ip, dma, payload, output_count, settings, timeout=5.0):
    from pynq import allocate

    # Each payload and reply is one AXI4-Stream packet of signed INT32 words.
    with allocate(shape=(len(payload),), dtype=np.int32) as source, \
            allocate(shape=(output_count,), dtype=np.int32) as target:
        source[:] = payload
        for name, value in settings.items():
            setattr(ip.register_map, name, int(value))
        dma.recvchannel.transfer(target)
        dma.sendchannel.transfer(source)
        ip.write(0x00, 1)  # AP_START on the axilite control port
        deadline = monotonic() + timeout
        while not (dma.recvchannel.idle and dma.sendchannel.idle):
            if monotonic() >= deadline:
                dma.sendchannel.stop()
                dma.recvchannel.stop()
                raise TimeoutError("DMA timed out. Check clocks, TLAST and AXI connections, then reload the overlay.")
            sleep(0.001)
        dma.sendchannel.wait()
        dma.recvchannel.wait()
        return np.asarray(target).copy()


def verify(overlay_path="d6_ecg.bit", fixture_path="results/demo/record_200.npz"):
    from pynq import Overlay

    overlay_path = Path(overlay_path)
    if not overlay_path.is_file() or not overlay_path.with_suffix(".hwh").is_file():
        raise FileNotFoundError("Place d6_ecg.bit and d6_ecg.hwh together before running the board test.")
    overlay = Overlay(str(overlay_path))
    with np.load(fixture_path, allow_pickle=False) as demo:
        signal = demo["signal"]
        samples = c_input(signal)
        blocks = []
        for start in range(0, len(samples), 1024):
            payload = samples[start:start + 1024]
            blocks.append(_exchange(overlay.qrs_axis_0, overlay.axi_dma_qrs, payload, len(payload),
                                    {"sample_count": len(payload), "reset_state": start == 0}))
        peaks = np.concatenate(blocks)
        peaks = peaks[peaks >= 0]
        np.testing.assert_array_equal(peaks, demo["peak_stream_expected"])
        print(f"QRS IP: {len(peaks)} peaks exactly matched the software fixture")
        mask = usable(peaks, len(signal))
        centers = peaks[mask]
        beats = pack_inputs(window_batch(signal, centers), rr_features(peaks)[mask], demo["rr_scale"])
        np.testing.assert_array_equal(beats, demo["packets"])
        blocks = []
        for start in range(0, len(beats), 16):
            batch = beats[start:start + 16]
            result = _exchange(overlay.cnn_axis_0, overlay.axi_dma_cnn, batch.reshape(-1), 5 * len(batch),
                               {"beat_count": len(batch)})
            blocks.append(result.reshape(-1, 5))
        logits = np.concatenate(blocks)
        np.testing.assert_array_equal(logits, demo["logits"])
        print(f"CNN IP: {len(logits)} x 5 logits exactly matched the software fixture")
        return signal, demo["reference"].copy(), centers, logits.argmax(axis=1)
