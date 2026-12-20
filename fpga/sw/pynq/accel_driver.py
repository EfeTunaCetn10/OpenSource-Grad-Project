"""Small PYNQ/host driver for the frozen netprog text format."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

COMMON = Path(__file__).resolve().parents[1] / "common"
if str(COMMON) not in sys.path:
    sys.path.insert(0, str(COMMON))
import accel_regs as R


def _decode(prefix, value):
    fields = {}
    marker = prefix + "_"
    for name in dir(R):
        if name.startswith(marker) and name.endswith("_LSB"):
            field = name[len(marker):-4]
            width = getattr(R, marker + field + "_WIDTH")
            fields[prefix + "." + field] = (value >> getattr(R, name)) & ((1 << width) - 1)
    return fields


class AccelDriverError(RuntimeError):
    """Base error carrying a decoded accelerator diagnostic snapshot."""

    def __init__(self, message, status, error, err_detail):
        self.status_raw, self.error_raw, self.err_detail_raw = status, error, err_detail
        self.status = _decode("STATUS", status)
        self.error = _decode("ERROR", error)
        self.err_detail = _decode("ERR_DETAIL", err_detail)
        active = {k: v for group in (self.status, self.error, self.err_detail)
                  for k, v in group.items() if v}
        super().__init__(f"{message}; STATUS=0x{status:08X} ERROR=0x{error:08X} "
                         f"ERR_DETAIL=0x{err_detail:08X} decoded={active}")


class PollTimeout(AccelDriverError):
    pass


class RegisterMismatch(AccelDriverError):
    pass


class DataMismatch(AccelDriverError):
    pass


class ProgramFormatError(ValueError):
    pass


class AccelDriver:
    def __init__(self, mmio, dma, allocate, compare=True, timeout=1.0):
        self.mmio, self.dma, self.allocate = mmio, dma, allocate
        self.compare, self.timeout = compare, timeout
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        self._last_received = {}
        self._inflight = {}

    @staticmethod
    def _read_mem(path):
        words = []
        for number, line in enumerate(path.read_text(encoding="ascii").splitlines(), 1):
            token = line.partition("#")[0].strip()
            if not token:
                continue
            try:
                word = int(token, 16)
            except ValueError as exc:
                raise ProgramFormatError(f"{path}:{number}: invalid hex beat") from exc
            if not 0 <= word < 1 << 64:
                raise ProgramFormatError(f"{path}:{number}: beat outside uint64")
            words.append(word)
        return words

    def _diagnostics(self):
        return (self.mmio.read(R.STATUS), self.mmio.read(R.ERROR), self.mmio.read(R.ERR_DETAIL))

    def _buffer(self, words):
        buf = self.allocate(shape=(8 * len(words),), dtype="u1")
        view = memoryview(buf).cast("B")
        for index, word in enumerate(words):
            view[index * 8:(index + 1) * 8] = word.to_bytes(8, "little")
        return buf

    @staticmethod
    def _words(buf):
        data = memoryview(buf).cast("B").tobytes()
        return [int.from_bytes(data[i:i + 8], "little") for i in range(0, len(data), 8)]

    @staticmethod
    def _free(buf):
        free = getattr(buf, "freebuffer", None)
        if free is not None:
            free()

    @staticmethod
    def _parse(prog, in_words, exp_words):
        # Reject invalid programs before changing registers or arming DMA.
        pending = set()
        operations = []
        for line_no, raw in enumerate(prog.read_text(encoding="ascii").splitlines(), 1):
            text = raw.split("#", 1)[0].strip()
            if not text:
                continue
            parts = text.split()
            op = parts[0]
            try:
                args = [int(token, 16) for token in parts[1:]]
            except ValueError as exc:
                raise ProgramFormatError(f"{prog}:{line_no}: invalid hex operand") from exc
            expected_arity = {"W": 2, "R": 3, "P": 3, "S": 2, "M": 2, "J": 0}
            if op not in expected_arity or len(args) != expected_arity[op]:
                raise ProgramFormatError(f"{prog}:{line_no}: malformed {op} operation")
            if any(arg < 0 or arg > 0xffffffff for arg in args):
                raise ProgramFormatError(f"{prog}:{line_no}: operand outside uint32")
            if op in ("W", "R", "P") and (args[0] > 0xfff or args[0] % 4):
                raise ProgramFormatError(f"{prog}:{line_no}: invalid register offset")
            if op in ("S", "M"):
                offset, count = args
                memory = in_words if op == "S" else exp_words
                if not count or offset + count > len(memory) or op in pending:
                    raise ProgramFormatError(f"{prog}:{line_no}: invalid or overlapping {op}")
                pending.add(op)
            if op == "J":
                pending.clear()
            operations.append((op, args))
        if pending:
            raise ProgramFormatError(f"{prog}: missing J")
        return operations

    def _wait_dma(self, direction, channel):
        # Simple DMA, one transfer per channel. Hold the buffer on failure
        # until the caller has reset the transport. Never free a live target.
        deadline = time.monotonic() + self.timeout
        while not channel.idle:
            if getattr(channel, "error", False):
                raise AccelDriverError(f"{direction} DMA error", *self._diagnostics())
            if time.monotonic() >= deadline:
                raise PollTimeout(f"{direction} DMA timeout", *self._diagnostics())
        channel.wait()  # includes receive cache invalidation
        buf = self._inflight.pop(direction)
        if getattr(channel, "transferred", len(buf)) != len(buf):
            self._free(buf)
            raise DataMismatch(f"{direction} DMA length mismatch", *self._diagnostics())

    def run_program(self, prog_path, *, _logits=None):
        prog = Path(prog_path)
        stem = prog.with_suffix("")
        in_words = self._read_mem(Path(str(stem) + "_in.mem"))
        exp_words = self._read_mem(Path(str(stem) + "_exp.mem"))
        if self._inflight:
            raise RuntimeError("DMA still pending. Reset DMA and accelerator before recreating driver")
        operations = self._parse(prog, in_words, exp_words)
        if _logits is not None:
            spans = [(args[0], args[0] + args[1]) for op, args in operations if op == "M"]
            for item in _logits:
                start, count = item["offset"], item["nbeats"]
                if start + count > len(exp_words) or not all(
                        any(lo <= i < hi for lo, hi in spans) for i in range(start, start + count)):
                    raise ProgramFormatError("logit range missing from DMA receives")
        sends, recvs, received = [], [], []
        self._last_received = {}

        def join():
            for buf in sends:
                self._wait_dma("send", self.dma.sendchannel)
                self._free(buf)
            sends.clear()
            for buf, offset, expected in recvs:
                self._wait_dma("recv", self.dma.recvchannel)
                actual = self._words(buf)
                received.extend(actual)
                self._last_received.update((offset + i, word) for i, word in enumerate(actual))
                self._free(buf)
                if self.compare and actual != expected:
                    status, error, detail = self._diagnostics()
                    raise DataMismatch(f"M offset 0x{offset:X}: expected {expected}, got {actual}",
                                       status, error, detail)
            recvs.clear()

        for op, args in operations:
            if op == "W":
                self.mmio.write(args[0], args[1])
            elif op == "R":
                value = self.mmio.read(args[0])
                if value & args[1] != args[2]:
                    status, error, detail = self._diagnostics()
                    raise RegisterMismatch(
                        f"R 0x{args[0]:03X}: (0x{value:08X} & 0x{args[1]:08X}) != 0x{args[2]:08X}",
                        status, error, detail)
            elif op == "P":
                deadline = time.monotonic() + self.timeout
                while self.mmio.read(args[0]) & args[1] != args[2]:
                    if time.monotonic() >= deadline:
                        status, error, detail = self._diagnostics()
                        raise PollTimeout(f"P 0x{args[0]:03X} timed out after {self.timeout:g} s",
                                          status, error, detail)
            elif op == "S":
                offset, count = args
                words = in_words[offset:offset + count]
                buf = self._buffer(words)
                self.dma.sendchannel.transfer(buf)
                self._inflight["send"] = buf
                sends.append(buf)
            elif op == "M":
                offset, count = args
                expected = exp_words[offset:offset + count]
                buf = self._buffer([0] * count)
                self.dma.recvchannel.transfer(buf)
                self._inflight["recv"] = buf
                recvs.append((buf, offset, expected))
            else:
                join()
        return received

    def classify(self, prog_path):
        prog = Path(prog_path)
        meta = json.loads(Path(str(prog.with_suffix("")) + "_meta.json").read_text(encoding="utf-8"))
        channels = meta.get("class_count") if isinstance(meta, dict) else None
        if (type(channels) is not int or channels <= 0 or
                not isinstance(meta.get("logits"), list) or not meta["logits"]):
            raise ProgramFormatError("missing logit metadata")
        for item in meta["logits"]:
            if (not isinstance(item, dict) or
                    any(type(item.get(k)) is not int for k in ("count", "offset", "nbeats")) or
                    item["offset"] < 0 or item["count"] <= 0 or item["count"] % channels or
                    item["nbeats"] != item["count"] // channels * ((channels + 7) // 8)):
                raise ProgramFormatError("inconsistent logit shape")
        self.run_program(prog, _logits=meta["logits"])
        classes = []
        for item in meta["logits"]:
            plane = item["count"] // channels
            # DMA is tile-major. Return the logical HWC argmax, excluding
            # zero-padded lanes even when every actual logit is negative.
            raw = [(self._last_received[item["offset"] + (c // 8) * plane + pixel]
                    >> (8 * (c % 8))) & 255
                   for pixel in range(plane) for c in range(channels)]
            logits = [byte - 256 if byte >= 128 else byte for byte in raw]
            classes.append(max(range(len(logits)), key=logits.__getitem__))
        return classes
