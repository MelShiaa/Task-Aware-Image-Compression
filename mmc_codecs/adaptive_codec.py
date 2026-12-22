import os
import numpy as np
import json
import struct
from .base_codec import (
    Encoder,
    Decoder,
    _write_bits,
    _read_bits
)

def load_label_map(image_id, kind, maps_dir):
    map_path = maps_dir / kind / f"{image_id}.npz"
    if not map_path.exists():
        raise FileNotFoundError(f"Missing importance map: {map_path}")
    with np.load(map_path) as data:
        block_map = data["block_map"].astype(np.uint8)
        info = {
            "H": int(data["original_height"]),
            "W": int(data["original_width"]),
            "pad_h": int(data["pad_height"]),
            "pad_w": int(data["pad_width"]),
        }
    return block_map, info


LEVEL_MULT = {
    "discrete_3level": np.array([2, 1, 0.5], dtype=float),
    "discrete_4level": np.array([2, 1.2, 0.8, 0.5], dtype=float),
}

def chroma_labels(m):
    h, w = m.shape
    return m.reshape(h//2, 2, w//2, 2).max(axis=(1, 3))

def per_block_tables(base, mult):
    return np.clip(np.round(base[None, :, :] * mult[:, None, None]), 1, 255)

def block_multipliers(labels, levels):
    """Single source of truth used by both encoder and decoder."""
    levels = np.asarray(levels, dtype=float)
    mult_y = levels[labels].ravel()
    mult_c = levels[chroma_labels(labels)].ravel()
    return mult_y, mult_c

def pack_labels(labels):
    flat = labels.ravel()
    n = len(flat)
    bits = []
    i = 0
    while i < n:
        v = int(flat[i])
        run = 1
        while i + run < n and flat[i + run] == v and run < 256:
            run += 1
        bits.append(format(v, "02b") + format(run - 1, "08b"))
        i += run
    packed, _ = _write_bits("".join(bits))
    return packed


def unpack_labels(blob, shape):
    n = shape[0] * shape[1]
    bits = _read_bits(blob, len(blob) * 8)
    out, pos = [], 0
    while len(out) < n:
        v = int(bits[pos:pos + 2], 2)
        run = int(bits[pos + 2:pos + 10], 2) + 1
        pos += 10
        out.extend([v] * run)
    if len(out) != n:
        raise ValueError("Label map length mismatch.")
    return np.array(out, dtype=np.uint8).reshape(shape)


def mmc_sizes(path):
    """
    Split an MMC1 or MMC2 file into byte counts, so that header overhead and
    side-information overhead can be reported separately from the payload.

    Returns a dict:
      total_bytes      - size of the whole file (use this for BPP)
      header_bytes     - magic(4) + header-length field(4) + JSON header
      payload_bytes    - entropy-coded coefficients
      side_info_bytes  - packed importance labels (0 for MMC1 files)
      format           - "MMC1" or "MMC2"
    """
    with open(path, "rb") as f:
        if f.read(4) != b"MMCO":
            raise ValueError("Invalid file: MMC magic bytes not found.")
        raw_len = f.read(4)
        if len(raw_len) != 4:
            raise ValueError("Truncated bitstream header.")
        header_len = struct.unpack(">I", raw_len)[0]
        header_bytes = f.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError("Truncated JSON header.")
        header = json.loads(header_bytes.decode("utf-8"))

    total = os.path.getsize(path)
    sizes = {
        "total_bytes": total,
        "header_bytes": 8 + header_len,
        "payload_bytes": header["payload_length"],
        "side_info_bytes": header.get("side_info", {}).get("length", 0),
        "format": header["format"],
    }
    if (sizes["header_bytes"] + sizes["payload_bytes"]
            + sizes["side_info_bytes"]) != total:
        raise ValueError("File layout mismatch.")
    return sizes


class AdaptiveEncoder(Encoder):
    def __init__(self, image_path, label_map, mult_levels):
        super().__init__(image_path)
        self.label_map = label_map
        self.mult_levels = np.asarray(mult_levels, dtype=float)
        self.mult_y = None
        self.mult_c = None

    def basic_quantization(self):
        h8, w8 = (np.array(self.ycbcr_subsampled[0].shape) // 8)
        if self.label_map.shape != (h8, w8):
            raise ValueError(f"map {self.label_map.shape} != blocks {(h8, w8)}")

        if self.label_map.max() == 0:      # no detection -> uniform quantization
            self.stored_labels = np.zeros((h8, w8), dtype=np.uint8)
            self.stored_levels = np.array([1.0])
        else:
            self.stored_labels = self.label_map.astype(np.uint8)
            self.stored_levels = self.mult_levels

        self.mult_y, self.mult_c = block_multipliers(self.stored_labels,
                                                     self.stored_levels)
        y, cb, cr = self.ycbcr_dct
        self.quantized_image = [
            np.round(y  / per_block_tables(self.q_luma,   self.mult_y)),
            np.round(cb / per_block_tables(self.q_chroma, self.mult_c)),
            np.round(cr / per_block_tables(self.q_chroma, self.mult_c)),
        ]

    def build_bitstream(self, output_path="compressed.mmc"):
        if not hasattr(self, "entropy_payload"):
            self.entropy_encode()
        side_blob = pack_labels(self.stored_labels)
        self.side_info_bytes = len(side_blob)

        header = {
            "format": "MMC2",
            "quality": int(self.quality),
            "original_height": int(self.image_shape[0]),
            "original_width": int(self.image_shape[1]),
            "pad_vertical": int(self.n_padding_vertical),
            "pad_horizontal": int(self.n_padding_horizontal),
            "subsampling": "4:2:0",
            "block_size": 8,
            "q_luma": self.q_luma.astype(int).tolist(),
            "q_chroma": self.q_chroma.astype(int).tolist(),
            "components": self.entropy_metadata,
            "payload_length": len(self.entropy_payload),
            "side_info": {
                "levels": self.stored_levels.tolist(),
                "label_shape": list(self.stored_labels.shape),
                "length": len(side_blob),
            },
        }
        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        with open(output_path, "wb") as f:
            f.write(b"MMCO")
            f.write(struct.pack(">I", len(header_bytes)))
            f.write(header_bytes)
            f.write(self.entropy_payload)
            f.write(side_blob)
        self.bitstream_path = output_path
        return output_path


class AdaptiveDecoder(Decoder):
    def __init__(self, bitstream_path):
        super().__init__(bitstream_path)
        self.mult_y = None
        self.mult_c = None

    def read_bitstream(self):
        with open(self.bitstream_path, "rb") as f:
            if f.read(4) != b"MMCO":
                raise ValueError("Invalid file: MMC magic bytes not found.")
            raw_len = f.read(4)
            if len(raw_len) != 4:
                raise ValueError("Truncated bitstream header.")
            header_len = struct.unpack(">I", raw_len)[0]
            header_bytes = f.read(header_len)
            if len(header_bytes) != header_len:
                raise ValueError("Truncated JSON header.")
            header = json.loads(header_bytes.decode("utf-8"))
            if header.get("format") != "MMC2":
                raise ValueError("Unsupported bitstream version.")
            payload = f.read(header["payload_length"])
            side_blob = f.read(header["side_info"]["length"])
            if f.read(1):
                raise ValueError("Unexpected trailing data.")

        if len(payload) != header["payload_length"]:
            raise ValueError("Payload length does not match header.")
        if len(side_blob) != header["side_info"]["length"]:
            raise ValueError("Side-info length does not match header.")

        self.header, self.payload = header, payload
        labels = unpack_labels(side_blob, tuple(header["side_info"]["label_shape"]))
        self.mult_y, self.mult_c = block_multipliers(labels,
                                                     header["side_info"]["levels"])
        return self.header, self.payload

    def decode(self):
        if self.header is None:
            self.read_bitstream()
        comps = self.entropy_decode()
        h = self.header["original_height"] + self.header["pad_vertical"]
        w = self.header["original_width"] + self.header["pad_horizontal"]
        qy = np.asarray(self.header["q_luma"], dtype=np.float64)
        qc = np.asarray(self.header["q_chroma"], dtype=np.float64)

        planes = []
        for i, blocks in enumerate(comps):
            base = qy if i == 0 else qc
            mult = self.mult_y if i == 0 else self.mult_c
            deq = blocks * per_block_tables(base, mult)
            spatial = self._idct_blocks(deq)
            ch, cw = (h, w) if i == 0 else (h // 2, w // 2)
            planes.append(self._join_blocks(spatial, ch, cw) + 128.0)

        y = planes[0] / 255.0
        cb = np.repeat(np.repeat(planes[1], 2, 0), 2, 1) / 255.0 - 0.5
        cr = np.repeat(np.repeat(planes[2], 2, 0), 2, 1) / 255.0 - 0.5
        r = y + 1.402 * cr
        b = y + 1.772 * cb
        g = (y - 0.299 * r - 0.114 * b) / 0.587
        rgb = np.clip(np.stack((r, g, b), axis=-1), 0, 1)
        oh, ow = self.header["original_height"], self.header["original_width"]
        self.reconstructed = (rgb[:oh, :ow] * 255).round().astype(np.uint8)
        return self.reconstructed