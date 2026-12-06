"""Exercise native Qwen4 HTTP requests with the local split checkpoint."""

from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from server_prefix_cache_test import server


def post(url, endpoint, body):
    req = Request(
        f"{url}/v1/{endpoint}", json.dumps(body).encode(),
        {"Content-Type": "application/json", "Authorization": "Bearer qwen4-server-test"},
    )
    with urlopen(req, timeout=90) as response:
        if not body.get("stream"):
            return json.load(response)
        events = [line[6:].strip() for line in response if line.startswith(b"data: ")]
        assert events and events[-1] == b"[DONE]", events[-2:]
        return [json.loads(event) for event in events[:-1]]


def complete_tokens(url, prompt, **options):
    events = post(url, "completions", {
        "prompt": prompt, "temperature": 0, "return_token_ids": True, "stream": True, **options,
    })
    choices = [choice for event in events for choice in event.get("choices", [])]
    assert choices and choices[-1]["finish_reason"] in ("length", "stop"), events[-2:]
    tokens = [token for choice in choices for token in choice.get("token_ids", [])]
    assert tokens, events[-2:]
    return tokens


def idle_health(url):
    # The final response can be written before the scheduler publishes its idle stats.
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        with urlopen(f"{url}/health", timeout=5) as response:
            health = json.load(response)
        if health["active_requests"] == 0:
            return health
        time.sleep(0.01)
    raise AssertionError("The request did not release its active slot")


def completion_prompt(padding):
    return (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n"
        + " x" * padding
        + "\nWhat is 2+2? Reply with one digit.<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )


def check_append_only_cache(executable, model):
    with server(executable, model, "--context", "128", "--greedy", "--shared-prefix-cache",
                "--kv-format", "f16", "--kv-transform", "bms") as (url, _):
        suffix = (
            "<|im_end|>\n<|im_start|>user\nWhat is 3+5? Reply with one digit.<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>"
        )
        for padding, position in ((0, 62), (1, 64), (2, 65)):
            prompt = completion_prompt(padding)
            request = {"prompt": prompt, "temperature": 0, "ignore_eos": True}
            probe = post(url, "completions", {**request, "max_tokens": 1, "cache_prompt": False})
            first_text = probe["choices"][0]["text"]
            assert first_text, probe
            baseline = idle_health(url)
            assert baseline["paged_kv"] and baseline["free_pages"] == baseline["global_kv_pages"], baseline

            seed = post(url, "completions", {**request, "max_tokens": 2})
            assert seed["usage"]["prompt_tokens"] + 1 == position, seed["usage"]
            assert seed["usage"]["completion_tokens"] == 2, seed["usage"]
            before = idle_health(url)
            assert before["cached_tokens_resident"] == position, before
            assert baseline["free_pages"] - before["free_pages"] == (position + 63) // 64, before

            # Only the first generated token was committed. A special token separates
            # it from the suffix so the tokenizer cannot merge across that boundary.
            extended = prompt + first_text + suffix
            warm = complete_tokens(url, extended, max_tokens=6, ignore_eos=True)
            after = idle_health(url)
            assert after["cache_hits"] == before["cache_hits"] + 1, after
            assert after["cached_tokens_total"] - before["cached_tokens_total"] == position, after
            cold = complete_tokens(url, extended, max_tokens=6, ignore_eos=True, cache_prompt=False)
            assert len(warm) == 6 and warm == cold, (position, warm, cold)

        terminal = post(url, "completions", {
            "prompt": completion_prompt(64), "max_tokens": 2, "temperature": 0, "ignore_eos": True,
        })
        assert terminal["usage"]["prompt_tokens"] == 126, terminal["usage"]
        assert terminal["usage"]["completion_tokens"] == 2, terminal["usage"]
        released = idle_health(url)
        assert released["cached_slots"] == released["cached_tokens_resident"] == 0, released
        assert released["reclaimable_pages"] == 0, released
        assert released["free_pages"] == baseline["free_pages"], released


def main(executable, model):
    rejected = subprocess.run(
        [executable, "--dflash2-model", model], text=True, capture_output=True, timeout=15,
    )
    assert rejected.returncode != 0 and "DFlash 2 is disabled" in rejected.stderr, rejected.stderr

    with server(executable, model, "--sessions", "4", "--context", "8192", "--greedy") as (url, health):
        assert health["status"] == "ok", health
        with urlopen(f"{url}/v1/models", timeout=5) as response:
            assert json.load(response)["data"], "The server did not advertise its loaded model"

        def chat(**options):
            return post(url, "chat/completions", {
                "messages": [{"role": "user", "content": "Explain why the sky looks blue."}],
                "temperature": 0, "max_tokens": 0, **options,
            })

        for options in (
            {"enable_thinking": False, "thinking_budget": 1},
            {"enable_thinking": True, "reasoning_budget": 0},
            {"reasoning_effort": "off", "reasoning_budget": 1},
            {"reasoning_effort": "high", "enable_thinking": False},
        ):
            try:
                chat(**options)
            except HTTPError as error:
                assert error.code == 400 and "conflicting thinking settings" in json.load(error)["error"]["message"]
            else:
                raise AssertionError(f"Accepted conflicting Qwen4 options {options}")
        for options in (
            {"reasoning_effort": ""},
            {"reasoning_effort": 1},
            {"enable_thinking": "false"},
            {"chat_template_kwargs": {"preserve_thinking": "true"}},
            {"chat_template_kwargs": []},
            {"top_k": 0},
            {"messages": [{"role": "user", "content": [{"type": "video_url"}]}]},
            {"messages": [{"role": "user", "content": [{"type": "audio_url"}]}]},
        ):
            try:
                chat(**options)
            except HTTPError as error:
                assert error.code == 400, (options, error.code)
            else:
                raise AssertionError(f"Accepted invalid Qwen4 options {options}")

        null_ok = chat(enable_thinking=None, reasoning_effort=None,
                       chat_template_kwargs={"preserve_thinking": None})["usage"]
        assert null_ok["prompt_tokens"] > 0, null_ok

        cold = chat(reasoning_effort="high", thinking_budget=4)["usage"]
        changed = chat(reasoning_effort="low", thinking_budget=1)["usage"]
        assert changed["prompt_tokens_details"]["cached_tokens"] == 0, changed
        warm = chat(reasoning_effort="high", thinking_budget=1, max_tokens=24)
        usage = warm["usage"]
        assert usage["prompt_tokens_details"]["cached_tokens"] == cold["prompt_tokens"] > 0, usage
        message = warm["choices"][0]["message"]
        assert message.get("reasoning_content") and message.get("content"), message
        off = chat(reasoning_effort="none", max_tokens=8)
        assert not off["choices"][0]["message"].get("reasoning_content"), off
        streamed = chat(reasoning_effort="none", max_tokens=8, stream=True,
                        stream_options={"include_usage": True})
        assert streamed[-2]["choices"][0]["finish_reason"] and streamed[-2]["usage"] is None
        assert streamed[-1]["choices"] == [] and streamed[-1]["usage"]["completion_tokens"] > 0
        streamed = chat(reasoning_effort="none", max_tokens=4, stream=True,
                        stream_options={"include_usage": False})
        assert streamed[-1]["choices"][0]["finish_reason"] and all("usage" not in chunk for chunk in streamed)
        text_array = chat(reasoning_effort="high", messages=[{
            "role": "user", "content": ["Explain ", {"type": "text", "text": "why the sky looks blue."}],
        }])["usage"]
        assert text_array["prompt_tokens"] == cold["prompt_tokens"], text_array

        history = [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "reasoning_content": "Two and two add up to four.", "content": "4"},
            {"role": "user", "content": "What is 3+5?"},
        ]
        preserved = chat(messages=history, reasoning_effort="none", preserve_thinking=True,
                         max_tokens=2, ignore_eos=True, prompt_cache_key="thinking-strip")["usage"]
        assert preserved["completion_tokens"] == 2, preserved
        stripped = chat(messages=history, reasoning_effort="none", preserve_thinking=False,
                        prompt_cache_key="thinking-strip")["usage"]
        assert stripped["prompt_tokens"] < preserved["prompt_tokens"], (preserved, stripped)
        assert stripped["prompt_tokens_details"]["cached_tokens"] == 0, stripped

        def complete(prompt):
            return complete_tokens(url, prompt, max_tokens=40, cache_prompt=False)

        prompts = ["def fib(n):", "The capital of Korea is",
                   "The opposite of left is", "256 divided by 8 is"]
        serial = [complete(prompt) for prompt in prompts]
        with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
            parallel = list(pool.map(complete, prompts))
        assert parallel == serial, "Concurrent Qwen4 greedy tokens differ from serial requests"

        continued = post(url, "completions", {
            "prompt": prompts[0], "max_tokens": 96, "ignore_eos": True,
            "temperature": 0, "cache_prompt": False,
        })
        assert continued["choices"][0]["finish_reason"] == "length", continued
        assert continued["usage"]["completion_tokens"] == 96, continued["usage"]

    check_append_only_cache(executable, model)


if __name__ == "__main__":
    main(*sys.argv[1:])
