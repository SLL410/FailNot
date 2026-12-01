"""Prefix reuse and request scoping through the native HTTP API."""

from contextlib import contextmanager
import json
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


@contextmanager
def server(executable, model, *flags):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    args = [executable, "--model", model, "--port", str(port), "--sessions", "1",
            "--context", "2048", "--paged-kv", "--prefill-chunk", "256", *flags]
    with tempfile.TemporaryFile(mode="w+") as log:
        proc = subprocess.Popen(args, stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline and proc.poll() is None:
                try:
                    with urlopen(f"{url}/health", timeout=1) as response:
                        health = json.load(response)
                except URLError:
                    time.sleep(0.1)
                    continue
                yield url, health
                return
            raise RuntimeError("Server did not start")
        except Exception:
            log.seek(0)
            print(log.read(), file=sys.stderr, end="")
            raise
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def complete(url, prompt, authorization=None, **options):
    body = {"prompt": prompt, "seed": 42, "temperature": 1.0, "max_tokens": 4}
    body.update(options)
    headers = {"Content-Type": "application/json"}
    if authorization:
        headers["Authorization"] = authorization
    request = Request(f"{url}/v1/completions", json.dumps(body).encode(), headers)
    try:
        with urlopen(request, timeout=90) as response:
            return json.load(response)
    except HTTPError as error:
        raise RuntimeError(error.read().decode()) from error


def cached(reply):
    return reply["usage"]["prompt_tokens_details"]["cached_tokens"]


def assert_same_completion(warm, cold):
    assert warm["choices"] == cold["choices"], (warm["choices"], cold["choices"])
    assert warm["usage"]["completion_tokens"] == cold["usage"]["completion_tokens"]


def main(executable, model):
    prompt = "Finish this sentence: Gemma is"
    auth = "Bearer test-cache-1"
    other_auth = "Bearer test-cache-2"
    with server(executable, model) as (url, health):
        assert health["prefix_cache_mode"] == "auth_isolated" and "cache_hits" not in health
        for _ in range(2):
            assert cached(complete(url, prompt)) == 0
            assert cached(complete(url, prompt, user="client", prompt_cache_key="key")) == 0

        assert cached(complete(url, prompt, auth, temperature=0)) == 0
        sampling = {"seed": 178, "presence_penalty": 0.8, "frequency_penalty": 0.5}
        warm = complete(url, prompt, auth, **sampling)
        cold = complete(url, prompt, other_auth, **sampling)
        assert cached(warm) == warm["usage"]["prompt_tokens"]
        assert cached(cold) == 0
        assert_same_completion(warm, cold)

        prefix = " hello" * 511
        assert cached(complete(url, prefix, auth, max_tokens=1)) == 0
        warm = complete(url, prefix, auth, **sampling)
        cold = complete(url, prefix, other_auth, **sampling)
        assert warm["usage"]["prompt_tokens"] == cached(warm) == 512
        assert cached(cold) == 0
        assert_same_completion(warm, cold)

        assert cached(complete(url, prefix + " world", auth, max_tokens=1)) == 0
        warm = complete(url, prefix + " again", auth, **sampling)
        cold = complete(url, prefix + " again", other_auth, **sampling)
        assert warm["usage"]["prompt_tokens"] == 513 and cached(warm) == 512, warm["usage"]
        assert cached(cold) == 0
        assert_same_completion(warm, cold)

    with server(executable, model, "--shared-prefix-cache") as (url, health):
        assert health["prefix_cache_mode"] == "shared"
        assert cached(complete(url, prompt)) == 0
        assert cached(complete(url, prompt)) > 0
        scope_a = {"user": "first\x1fsecond", "prompt_cache_key": "third"}
        scope_b = {"user": "first", "prompt_cache_key": "second\x1fthird"}
        assert cached(complete(url, prompt, **scope_a)) == 0
        assert cached(complete(url, prompt, **scope_b)) == 0
        assert cached(complete(url, prompt, **scope_b)) > 0


if __name__ == "__main__":
    main(*sys.argv[1:])
