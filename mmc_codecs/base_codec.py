import numpy as np
from PIL import Image
from scipy.fft import dct, idct
import json
from collections import Counter
import heapq
import struct


def _category(value):
    value = int(value)
    return 0 if value == 0 else abs(value).bit_length()


def _amplitude_bits(value, size):
    value = int(value)
    if size == 0:
        return ""
    if value >= 0:
        return format(value, f"0{size}b")
    return format((1 << size) - 1 + value, f"0{size}b")


def _bits_to_amplitude(bits):
    if not bits:
        return 0
    n = int(bits, 2)
    if n >= (1 << (len(bits) - 1)):
        return n
    return n - ((1 << len(bits)) - 1)


def _build_huffman(symbols):
    """Build a deterministic Huffman code. Returns {symbol: bit-string}."""
    counts = Counter(symbols)
    if not counts:
        counts = Counter({0: 1})
    heap = []
    serial = 0
    for sym, freq in sorted(counts.items(), key=lambda x: repr(x[0])):
        heapq.heappush(heap, (freq, serial, ("leaf", sym)))
        serial += 1
    if len(heap) == 1:
        only = heap[0][2][1]
        return {only: "0"}

    while len(heap) > 1:
        f1, _, n1 = heapq.heappop(heap)
        f2, _, n2 = heapq.heappop(heap)
        heapq.heappush(heap, (f1 + f2, serial, ("node", n1, n2)))
        serial += 1

    codes = {}
    def walk(node, prefix):
        if node[0] == "leaf":
            codes[node[1]] = prefix or "0"
        else:
            walk(node[1], prefix + "0")
            walk(node[2], prefix + "1")
    walk(heap[0][2], "")
    return codes


def _write_bits(bit_string):
    """Pack a bit string into bytes; return bytes and number of valid bits."""
    valid = len(bit_string)
    padded = bit_string + ("0" * ((8 - valid % 8) % 8))
    return bytes(int(padded[i:i+8], 2) for i in range(0, len(padded), 8)), valid


def _read_bits(data, valid_bits):
    return "".join(f"{byte:08b}" for byte in data)[:valid_bits]


class Encoder:
    """
    Extension of the user's original Encoder.
    Existing processing methods are retained; only broken/generalization-sensitive
    methods are overridden, and entropy/bitstream methods are added.
    """

    def __init__(self, image_path):
        self.image_path = image_path
        self.image = None
        self.rgb = None
        self.ycbcr = None
        self.ycbcr_dct = None
        self.n_padding_vertical = None
        self.n_padding_horizontal = None
        self.image_shape = None

        self.quality = 50
        self._q_luma_base = np.array(
            [[16, 11, 10, 16, 24, 40, 51, 61],
            [12, 12, 14, 19, 26, 58, 60, 55],
            [14, 13, 16, 24, 40, 57, 69, 56],
            [14, 17, 22, 29, 51, 87, 80, 62],
            [18, 22, 37, 56, 68, 109, 103, 77],
            [24, 35, 55, 64, 81, 104, 113, 92],
            [49, 64, 78, 87, 103, 121, 120, 101],
            [72, 92, 95, 98, 112, 100, 103, 99]])
        self._q_chroma_base = np.full((8, 8), 99)  # everything outside the top-left 4x4 is 99
        self._q_chroma_base[:4, :4] = [
            [17, 18, 24, 47],
            [18, 21, 26, 66],
            [24, 26, 56, 99],
            [47, 66, 99, 99]]


    def imread_rgb(self):
        img = Image.open(self.image_path).convert("RGB")
        self.image_shape = img.size[1], img.size[0]
        self.image = np.asarray(img, dtype=np.float64) / 255.0


    @staticmethod
    def scale_table(base, quality):
        s = 5000/quality if quality < 50 else 200 - 2*quality
        return np.clip(np.floor((base*s + 50)/100), 1, 255)

    @property
    def q_chroma(self):
        if self.quality==50:
            return self._q_chroma_base
        return self.scale_table(self._q_chroma_base, self.quality)

    @property
    def q_luma(self):
        if self.quality == 50:
            return self._q_luma_base
        return self.scale_table(self._q_luma_base, self.quality)


    @staticmethod
    def add_padding(array, multiple=16):
        """
        Pads a 2D array to dimensions divisible by multiple.
        """

        height, width = np.shape(array)
        n_pad_v = (multiple - (height % multiple)) % multiple  # vertical
        n_pad_h = (multiple - (width % multiple)) % multiple  # horizontal

        padded_array = np.pad(
            array,
            ((0, n_pad_v), (0, n_pad_h)),
            mode="edge"
        )
        return padded_array, n_pad_v, n_pad_h

    def preprocess_image(self):
        self.imread_rgb()
        rgb = self.image
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]

        y = 0.299*r + 0.587*g + 0.114*b
        cb = (b-y)/1.772 + 0.5
        cr = (r-y)/1.402 + 0.5

        ycbcr = np.stack((y, cb, cr), axis=0) * 255.0
        # Level shift: Y is centered at 128; chroma is centered at 128 as well.
        ycbcr -= 128.0

        padded = []
        for channel in ycbcr:
            arr, pad_v, pad_h = self.add_padding(channel, multiple=16)
            padded.append(arr)
        self.n_padding_vertical = pad_v
        self.n_padding_horizontal = pad_h
        self.ycbcr = np.stack(padded, axis=0)




    def chroma_subsampling(self):
        y, cb, cr = self.ycbcr
        h, w = y.shape
        if h % 2 or w % 2:
            raise ValueError("4:2:0 subsampling requires even padded dimensions.")
        cb_small = cb.reshape(h//2, 2, w//2, 2).mean(axis=(1, 3))
        cr_small = cr.reshape(h//2, 2, w//2, 2).mean(axis=(1, 3))
        self.ycbcr_subsampled = [y, cb_small, cr_small]

    @staticmethod
    def block_splitting(array, blk_height=8, blk_width=8):
        """Splits a 2D array to m*n blocks.(8*8 by default)"""
        splitted_blocks = []
        arr_height, arr_width = np.shape(array)
        for row in range(0, arr_height, blk_height):
            for col in range(0, arr_width, blk_width):
                block = array[row: row + blk_height, col: col + blk_width]
                splitted_blocks.append(block)
        return splitted_blocks


    @staticmethod    
    def dct_operation(blocks):
        # Apply 2D DCT (Type-II) on the last two axes of each 8x8 block
        temp = dct(blocks, type=2, norm='ortho', axis=-2)
        dct_blocks = dct(temp, type=2, norm='ortho', axis=-1)
        return dct_blocks

    def apply_dct(self):
        # todos: block splitting
        y_blocks = self.block_splitting(self.ycbcr_subsampled[0])
        cb_blocks = self.block_splitting(self.ycbcr_subsampled[1])
        cr_blocks = self.block_splitting(self.ycbcr_subsampled[2])


        # todos: dct operation on each block

        # apply dct on blocks of each channel
        self.ycbcr_dct = [self.dct_operation(blks) for blks in [y_blocks, cb_blocks, cr_blocks]]

    @staticmethod
    def quantize(block, q_table=None):
        """
        Quantizes 8*8 block with a given q_table(=base table if its None).
        returns a 8*8 quantized block.
        By using this method we can pass different quantization tables for different blocks.
        But for now in this basic codec we pass all three channels blocks by using broadcasting of numpy.
        """
        return np.round(block / q_table)

    def basic_quantization(self):
        y_quantized = self.quantize(self.ycbcr_dct[0], self.q_luma)
        cb_quantized = self.quantize(self.ycbcr_dct[1], self.q_chroma)
        cr_quantized = self.quantize(self.ycbcr_dct[2], self.q_chroma)
        self.quantized_image = [y_quantized, cb_quantized, cr_quantized]



    @staticmethod
    def zigzag_iteration(rows=8, cols=8):
        # Diagonal traversal, beginning at the DC coefficient.
        result = []
        for diagonal in range(rows + cols - 1):
            cells = []
            r_start = max(0, diagonal - (cols - 1))
            r_end = min(rows - 1, diagonal)
            for r in range(r_start, r_end + 1):
                c = diagonal - r
                cells.append((r, c))
            if diagonal % 2 == 0:
                cells.reverse()
            result.extend(cells)
        return result

    @property
    def zigzag_cache(self):
        return self.zigzag_iteration()


    def entropy_encode(self):
        """
        JPEG-like entropy coding:
        - DC differential coding + category Huffman code + amplitude bits
        - AC run/size symbols + EOB/ZRL + amplitude bits
        Each component has its own DC and AC Huffman tables.
        """
        if not hasattr(self, "quantized_image"):
            raise RuntimeError("Call basic_quantization() before entropy_encode().")

        order = self.zigzag_cache
        components = []
        all_payload = bytearray()
        component_meta = []

        for channel_blocks in self.quantized_image:
            dc_symbols, ac_symbols = [], []
            block_records = []
            previous_dc = 0

            for block in channel_blocks:
                seq = [int(block[r, c]) for r, c in order]

                diff = seq[0] - previous_dc
                previous_dc = seq[0]
                dc_size = _category(diff)
                dc_symbols.append(dc_size)
                dc_amplitude = _amplitude_bits(diff, dc_size)

                block_ac_symbols, block_ac_amplitudes = [], []
                run = 0
                for value in seq[1:]:
                    if value == 0:
                        run += 1
                        continue
                    while run >= 16:
                        block_ac_symbols.append((15, 0))  # ZRL
                        block_ac_amplitudes.append("")
                        ac_symbols.append((15, 0))
                        run -= 16
                    size = _category(value)
                    block_ac_symbols.append((run, size))
                    block_ac_amplitudes.append(_amplitude_bits(value, size))
                    ac_symbols.append((run, size))
                    run = 0
                if run:
                    block_ac_symbols.append((0, 0))  # EOB
                    block_ac_amplitudes.append("")
                    ac_symbols.append((0, 0))

                block_records.append((dc_size, dc_amplitude,
                                      block_ac_symbols, block_ac_amplitudes))

            dc_table = _build_huffman(dc_symbols)
            ac_table = _build_huffman(ac_symbols)

            # Important: emit DC and AC data block-by-block, as Decoder expects.
            bits = []
            for dc_size, dc_amplitude, block_ac_symbols, block_ac_amplitudes in block_records:
                bits.append(dc_table[dc_size])
                bits.append(dc_amplitude)
                for symbol, amplitude in zip(block_ac_symbols, block_ac_amplitudes):
                    bits.append(ac_table[symbol])
                    bits.append(amplitude)

            bit_string = "".join(bits)
            packed, valid_bits = _write_bits(bit_string)
            offset = len(all_payload)
            all_payload.extend(packed)

            component_meta.append({
                "dc_table": [[int(k), v] for k, v in dc_table.items()],
                "ac_table": [[list(k), v] for k, v in ac_table.items()],
                "valid_bits": valid_bits,
                "byte_length": len(packed),
                "block_count": len(channel_blocks),
            })

        self.entropy_payload = bytes(all_payload)
        self.entropy_metadata = component_meta
        return self.entropy_payload, self.entropy_metadata

    def build_bitstream(self, output_path="compressed.mmc"):
        """
        Custom, self-describing container:
        magic(4) + header_length(4, big-endian) + UTF-8 JSON header + payload.
        This is a project-specific JPEG-like format, not a standards-compliant .jpg.
        """
        if not hasattr(self, "entropy_payload"):
            self.entropy_encode()

        header = {
            "format": "MMC1",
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
        }
        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        with open(output_path, "wb") as f:
            f.write(b"MMCO")
            f.write(struct.pack(">I", len(header_bytes)))
            f.write(header_bytes)
            f.write(self.entropy_payload)

        self.bitstream_path = output_path
        return output_path

    def encode(self, quality=None, output_path="compressed.mmc"):
        if quality:
            self.quality = quality
        self.preprocess_image()
        self.chroma_subsampling()
        self.apply_dct()
        self.basic_quantization()
        self.entropy_encode()
        return self.build_bitstream(output_path)


class Decoder:
    """Decoder paired with the custom MMC1 bitstream written by Encoder."""

    def __init__(self, bitstream_path):
        self.bitstream_path = bitstream_path
        self.header = None
        self.payload = None
        self.reconstructed = None

    def read_bitstream(self):
        with open(self.bitstream_path, "rb") as f:
            magic = f.read(4)
            if magic != b"MMCO":
                raise ValueError("Invalid file: MMC magic bytes not found.")
            raw_len = f.read(4)
            if len(raw_len) != 4:
                raise ValueError("Truncated bitstream header.")
            header_len = struct.unpack(">I", raw_len)[0]
            header_bytes = f.read(header_len)
            if len(header_bytes) != header_len:
                raise ValueError("Truncated JSON header.")
            self.header = json.loads(header_bytes.decode("utf-8"))
            self.payload = f.read()

        if self.header.get("format") != "MMC1":
            raise ValueError("Unsupported bitstream version.")
        if len(self.payload) != self.header["payload_length"]:
            raise ValueError("Payload length does not match header.")
        return self.header, self.payload

    @staticmethod
    def _decode_huffman(bit_string, table_pairs):
        reverse = {code: symbol for symbol, code in table_pairs}
        decoded = []
        code = ""
        for bit in bit_string:
            code += bit
            if code in reverse:
                decoded.append(reverse[code])
                code = ""
        if code:
            raise ValueError("Invalid Huffman bit sequence.")
        return decoded

    @staticmethod
    def _table_pairs(raw_table, is_ac=False):
        if is_ac:
            return [(tuple(item[0]), item[1]) for item in raw_table]
        return [(int(item[0]), item[1]) for item in raw_table]

    def entropy_decode(self):
        if self.header is None:
            self.read_bitstream()

        decoded_components = []
        offset = 0
        for meta in self.header["components"]:
            length = meta["byte_length"]
            component_bytes = self.payload[offset:offset+length]
            offset += length
            bit_string = _read_bits(component_bytes, meta["valid_bits"])

            dc_pairs = self._table_pairs(meta["dc_table"])
            ac_pairs = self._table_pairs(meta["ac_table"], is_ac=True)
            dc_reverse = {code: symbol for symbol, code in dc_pairs}
            ac_reverse = {code: symbol for symbol, code in ac_pairs}

            # Decode block stream using category and run/size Huffman symbols.
            pos = 0
            blocks = []
            previous_dc = 0
            for _ in range(meta["block_count"]):
                code = ""
                while code not in dc_reverse:
                    if pos >= len(bit_string):
                        raise ValueError("Unexpected end while decoding DC.")
                    code += bit_string[pos]
                    pos += 1
                dc_size = dc_reverse[code]
                amp = bit_string[pos:pos+dc_size]
                pos += dc_size
                dc_diff = _bits_to_amplitude(amp)
                dc_value = previous_dc + dc_diff
                previous_dc = dc_value

                sequence = [dc_value]
                while len(sequence) < 64:
                    code = ""
                    while code not in ac_reverse:
                        if pos >= len(bit_string):
                            raise ValueError("Unexpected end while decoding AC.")
                        code += bit_string[pos]
                        pos += 1
                    run, size = ac_reverse[code]
                    if (run, size) == (0, 0):  # EOB
                        sequence.extend([0] * (64-len(sequence)))
                        break
                    if (run, size) == (15, 0):  # ZRL
                        sequence.extend([0] * 16)
                        continue
                    sequence.extend([0] * run)
                    amp = bit_string[pos:pos+size]
                    pos += size
                    sequence.append(_bits_to_amplitude(amp))

                if len(sequence) != 64:
                    raise ValueError("Decoded AC sequence has invalid length.")
                block = np.zeros((8, 8), dtype=np.float64)
                for value, (r, c) in zip(sequence, Decoder.zigzag_iteration()):
                    block[r, c] = value
                blocks.append(block)
            decoded_components.append(np.stack(blocks, axis=0))
        return decoded_components

    @staticmethod
    def zigzag_iteration(rows=8, cols=8):
        result = []
        for diagonal in range(rows + cols - 1):
            cells = []
            r_start = max(0, diagonal - (cols - 1))
            r_end = min(rows - 1, diagonal)
            for r in range(r_start, r_end + 1):
                c = diagonal - r
                cells.append((r, c))
            if diagonal % 2 == 0:
                cells.reverse()
            result.extend(cells)
        return result

    @staticmethod
    def _idct_blocks(blocks):
        temp = idct(blocks, type=2, norm="ortho", axis=-1)
        return idct(temp, type=2, norm="ortho", axis=-2)

    @staticmethod
    def _join_blocks(blocks, height, width, block_size=8):
        result = np.zeros((height, width), dtype=np.float64)
        idx = 0
        for row in range(0, height, block_size):
            for col in range(0, width, block_size):
                result[row:row+block_size, col:col+block_size] = blocks[idx]
                idx += 1
        if idx != len(blocks):
            raise ValueError("Block count does not match padded dimensions.")
        return result

    def decode(self):
        if self.header is None:
            self.read_bitstream()
        quantized_components = self.entropy_decode()

        h = self.header["original_height"] + self.header["pad_vertical"]
        w = self.header["original_width"] + self.header["pad_horizontal"]
        qy = np.asarray(self.header["q_luma"], dtype=np.float64)
        qc = np.asarray(self.header["q_chroma"], dtype=np.float64)

        padded_channels = []
        for index, blocks in enumerate(quantized_components):
            qtable = qy if index == 0 else qc
            dequantized = blocks * qtable
            spatial_blocks = self._idct_blocks(dequantized)
            if index == 0:
                ch, cw = h, w
            else:
                ch, cw = h//2, w//2
            channel = self._join_blocks(spatial_blocks, ch, cw)
            padded_channels.append(channel + 128.0)

        y = padded_channels[0]
        cb_small, cr_small = padded_channels[1], padded_channels[2]
        cb = np.repeat(np.repeat(cb_small, 2, axis=0), 2, axis=1)
        cr = np.repeat(np.repeat(cr_small, 2, axis=0), 2, axis=1)

        # Inverse of the RGB->YCbCr equations used by Encoder.
        y = y / 255.0
        cb = cb / 255.0 - 0.5
        cr = cr / 255.0 - 0.5
        r = y + 1.402 * cr
        b = y + 1.772 * cb
        g = (y - 0.299*r - 0.114*b) / 0.587
        rgb = np.stack((r, g, b), axis=-1)
        rgb = np.clip(rgb, 0.0, 1.0)

        oh = self.header["original_height"]
        ow = self.header["original_width"]
        self.reconstructed = (rgb[:oh, :ow] * 255.0).round().astype(np.uint8)
        return self.reconstructed

    def show(self):
        if self.reconstructed is None:
            self.decode()
        Image.fromarray(self.reconstructed).show()