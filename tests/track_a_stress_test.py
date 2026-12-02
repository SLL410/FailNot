#!/usr/bin/env python3
"""Track A E2E stress tests on live failnot-server --mmproj:
1. 64 MP multi-image RGB byte-cap throttling (4x 8000x8000 = 4x 192 MiB = 768 MiB total RGB
   with --cpu-threads 4): polls live VmRSS every 2 ms throughout the request (not startup-polluted
   VmHWM) to verify the 256 MiB in-flight RGB semaphore serializes decodes without a >=768 MiB spike.
2. Mid-request streaming cancellation:
   opens a raw TCP socket for a long SSE multimodal stream (max_tokens=512), reads 3 SSE data
   chunks, then calls sock.shutdown(SHUT_RDWR) + sock.close() to genuinely tear down the TCP
   socket mid-generation. Verifies active_requests returns to 0 rapidly and a follow-up request
   completes cleanly with HTTP 200.
"""
import base64
import json
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.request
import zlib


def make_solid_png(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    """Builds a valid RGB PNG of arbitrary dimensions fast using zlib compression."""
    r, g, b = rgb
    row = b"\x00" + bytes([r, g, b]) * width
    comp = zlib.compressobj(level=1)
    chunks = []
    block = row * 64
    full_blocks, rem = divmod(height, 64)
    for _ in range(full_blocks):
        chunks.append(comp.compress(block))
    if rem:
        chunks.append(comp.compress(row * rem))
    chunks.append(comp.flush())
    idat = b"".join(chunks)

    def png_chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", ihdr)
        + png_chunk(b"IDAT", idat)
        + png_chunk(b"IEND", b"")
    )


def get_rss_mib(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_health(port: int, timeout: float = 90.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
                if r.status == 200:
                    return json.loads(r.read().decode("utf-8"))
        except Exception:
            time.sleep(0.25)
    raise RuntimeError("server did not become healthy in time")


def main() -> int:
    if len(sys.argv) < 4:
        print("Usage: track_a_stress_test.py <failnot-server> <model.gguf> <mmproj.gguf>")
        return 1
    server_bin, model_path, mmproj_path = sys.argv[1], sys.argv[2], sys.argv[3]
    port = pick_free_port()

    cmd = [
        server_bin,
        "--model", model_path,
        "--mmproj", mmproj_path,
        "--vision-max-tokens", "70",
        "--vision-batch-tokens", "560",
        "--cpu-threads", "4",
        "--sessions", "2",
        "--context", "4096",
        "--kv-format", "f16",
        "--prefill-backend", "wmma",
        "--fast-attention",
        "--tiled-prefill-attention",
        "--decode-graph",
        "--no-thinking",
        "--greedy",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        health = wait_health(port)
        assert health.get("vision") is True, f"vision not enabled: {health}"
        rss_base = get_rss_mib(proc.pid)
        print(f"Server ready on :{port} (baseline live VmRSS={rss_base:.1f} MiB)")

        # ------------------------------------------------------------------
        # Test 1: Direct 256 MiB RGB byte-cap check (4x 8000x8000 = 768 MiB RGB)
        # Each 8000x8000 RGB buffer is 192 MiB. Without the 256 MiB semaphore,
        # 4 worker threads would hold 4 x 192 = 768 MiB simultaneously.
        # Poll live VmRSS every 2 ms to observe the real decode RSS peak!
        # ------------------------------------------------------------------
        print("Generating 4x 8000x8000 (64 MP, 192 MiB RGB each = 768 MiB total) PNGs...")
        b64_red = base64.b64encode(make_solid_png(8000, 8000, (220, 20, 20))).decode("ascii")
        b64_blue = base64.b64encode(make_solid_png(8000, 8000, (20, 20, 220))).decode("ascii")
        b64_green = base64.b64encode(make_solid_png(8000, 8000, (20, 220, 20))).decode("ascii")
        b64_yellow = base64.b64encode(make_solid_png(8000, 8000, (230, 230, 20))).decode("ascii")

        payload_64mp = {
            "model": "gemma4",
            "max_tokens": 32,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_red}"}},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_blue}"}},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_green}"}},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_yellow}"}},
                        {"type": "text", "text": "List the dominant color of images 1, 2, 3, and 4 in order."},
                    ],
                }
            ],
        }

        stop_poll = threading.Event()
        peak_rss = rss_base
        samples = 0

        def poll_rss() -> None:
            nonlocal peak_rss, samples
            while not stop_poll.is_set():
                cur = get_rss_mib(proc.pid)
                if cur > peak_rss:
                    peak_rss = cur
                samples += 1
                time.sleep(0.002)

        poller = threading.Thread(target=poll_rss, daemon=True)
        poller.start()
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(payload_64mp).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=120.0) as resp:
                assert resp.status == 200
                body = json.loads(resp.read().decode("utf-8"))
        finally:
            stop_poll.set()
            poller.join(timeout=2.0)

        dt_64mp = time.perf_counter() - t0
        rss_after = get_rss_mib(proc.pid)
        rss_peak_delta = peak_rss - rss_base
        text_64mp = body["choices"][0]["message"]["content"].strip()
        print(
            f"Test 1 (4x 64 MP = 768 MiB total RGB): PASS in {dt_64mp:.2f}s "
            f"(samples={samples}) | base={rss_base:.1f} MiB peak={peak_rss:.1f} MiB "
            f"after={rss_after:.1f} MiB peak_delta={rss_peak_delta:.1f} MiB | reply={text_64mp!r}"
        )
        # 1 in-flight 64 MP image (~192 MiB RGB + stb/resize scratch ~60-120 MiB) must stay well
        # below 4 concurrent images (>= 768 MiB). Cap at 480 MiB delta.
        assert samples >= 10, f"too few RSS samples ({samples})"
        assert rss_peak_delta < 480.0, (
            f"Live VmRSS peak delta {rss_peak_delta:.1f} MiB exceeded 480 MiB "
            f"(256 MiB RGB byte-cap failed to serialize 4x 192 MiB decodes)"
        )

        # ------------------------------------------------------------------
        # Test 2: Genuine TCP socket close mid-SSE streaming + follow-up request
        # Uses raw socket + explicit shutdown(SHUT_RDWR) + close() so the OS
        # immediately delivers TCP FIN/RST to failnot-server mid-generation.
        # ------------------------------------------------------------------
        small_green = base64.b64encode(make_solid_png(128, 128, (20, 220, 20))).decode("ascii")
        payload_stream = json.dumps({
            "model": "gemma4",
            "max_tokens": 512,
            "temperature": 0.0,
            "stream": True,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{small_green}"}},
                        {"type": "text", "text": "Write a long, detailed 400-word essay about the color of this image."},
                    ],
                }
            ],
        }).encode("utf-8")

        raw_http = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(payload_stream)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii") + payload_stream

        sock = socket.create_connection(("127.0.0.1", port), timeout=30.0)
        sock.sendall(raw_http)
        fp = sock.makefile("rb", buffering=0)
        status_line = fp.readline().decode("ascii", errors="replace").strip()
        assert "200" in status_line, f"unexpected HTTP status: {status_line}"
        # Skip HTTP headers
        while True:
            hdr = fp.readline()
            if hdr in (b"\r\n", b"\n", b""):
                break
        chunks_read = 0
        while chunks_read < 3:
            line = fp.readline()
            if not line:
                break
            if line.startswith(b"data: ") and not line.startswith(b"data: [DONE]"):
                chunks_read += 1
        assert chunks_read >= 3, f"expected 3 SSE chunks before abort, got {chunks_read}"
        # Genuinely tear down TCP connection mid-stream!
        t_abort = time.perf_counter()
        fp.close()
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        sock.close()
        print(f"Test 2a: Torn down raw TCP SSE socket after {chunks_read} chunks.")

        # Server must observe disconnect and free active slot promptly (< 1.5s, well before 512 tok).
        cancel_done = False
        while time.perf_counter() - t_abort < 1.5:
            h_mid = wait_health(port, timeout=2.0)
            if h_mid.get("active_requests", 1) == 0:
                cancel_done = True
                break
            time.sleep(0.05)
        cancel_dt = time.perf_counter() - t_abort
        assert cancel_done, f"server did not cancel aborted SSE stream promptly ({cancel_dt:.2f}s)"

        payload_followup = {
            "model": "gemma4",
            "max_tokens": 24,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{small_green}"}},
                        {"type": "text", "text": "What single color is this image? Reply with one word."},
                    ],
                }
            ],
        }
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(payload_followup).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req2, timeout=30.0) as resp2:
            assert resp2.status == 200
            body2 = json.loads(resp2.read().decode("utf-8"))
        text_followup = body2["choices"][0]["message"]["content"].strip()
        assert "green" in text_followup.lower(), f"unexpected follow-up reply: {text_followup!r}"
        print(
            f"Test 2b (post-cancel follow-up, cancel_detected={cancel_dt*1000:.0f} ms): "
            f"PASS | reply={text_followup!r} | active=0"
        )
        print("\nALL TRACK A 64MP & CANCEL STRESS TESTS PASSED!")
        return 0
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
