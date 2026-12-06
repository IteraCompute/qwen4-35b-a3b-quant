"""Zero-dependency OpenAI-compatible smoke & throughput evaluator for Qwen4-35B-A3B.

Runs deterministic functional checks against a live vLLM or SGLang server:
1. Bilingual math reasoning (EN + ZH)
2. Structured JSON / Python coding check
3. Tool-calling schema emission check (`--enable-auto-tool-choice --tool-call-parser qwen4`)
4. Throughput and latency summary written to JSON for release documentation.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path


def post_chat(base_url: str, payload: dict, api_key: str, timeout: int = 180) -> tuple[dict, float]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0
    return body, elapsed


def run_suite(base_url: str, model: str, api_key: str) -> dict:
    tests = [
        {
            "name": "math_en",
            "payload": {
                "model": model,
                "temperature": 0.0,
                "max_tokens": 512,
                "messages": [
                    {
                        "role": "user",
                        "content": "Compute (37 * 24) - 189. Reply with the final integer clearly.",
                    }
                ],
            },
            "expected_substring": "699",
        },
        {
            "name": "math_zh",
            "payload": {
                "model": model,
                "temperature": 0.0,
                "max_tokens": 512,
                "messages": [
                    {
                        "role": "user",
                        "content": "一个仓库原有 480 箱货物，先运走 35%，再新进 128 箱，现在共有多少箱？请直接给出准确数字。",
                    }
                ],
            },
            "expected_substring": "440",
        },
        {
            "name": "coding_python",
            "payload": {
                "model": model,
                "temperature": 0.0,
                "max_tokens": 512,
                "messages": [
                    {
                        "role": "user",
                        "content": "Write a one-function Python snippet `def is_palindrome(s: str) -> bool:` ignoring case and spaces.",
                    }
                ],
            },
            "expected_substring": "def is_palindrome",
        },
        {
            "name": "tool_call",
            "payload": {
                "model": model,
                "temperature": 0.0,
                "max_tokens": 512,
                "messages": [
                    {
                        "role": "user",
                        "content": "Check the current weather in Tokyo in celsius.",
                    }
                ],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Get weather for a city",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "city": {"type": "string"},
                                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                                },
                                "required": ["city"],
                            },
                        },
                    }
                ],
            },
            "expect_tool_name": "get_weather",
        },
    ]

    results = []
    total_completion_tokens = 0
    total_elapsed = 0.0

    for item in tests:
        body, elapsed = post_chat(base_url, item["payload"], api_key)
        choice = body["choices"][0]["message"]
        content = choice.get("content") or ""
        tool_calls = choice.get("tool_calls") or []
        usage = body.get("usage") or {}
        comp_tokens = int(usage.get("completion_tokens") or 0)
        total_completion_tokens += comp_tokens
        total_elapsed += elapsed

        if "expected_substring" in item:
            passed = item["expected_substring"] in content
        else:
            passed = any(
                (tc.get("function") or {}).get("name") == item["expect_tool_name"]
                for tc in tool_calls
            )

        results.append(
            {
                "name": item["name"],
                "passed": passed,
                "elapsed_s": round(elapsed, 3),
                "completion_tokens": comp_tokens,
                "tok_per_s": round(comp_tokens / elapsed, 2) if elapsed > 0 and comp_tokens else None,
                "content_preview": content[:200],
                "tool_calls": tool_calls,
            }
        )

    return {
        "model": model,
        "base_url": base_url,
        "all_passed": all(r["passed"] for r in results),
        "aggregate_tok_per_s": round(total_completion_tokens / total_elapsed, 2)
        if total_elapsed > 0 and total_completion_tokens
        else None,
        "tests": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    summary = run_suite(args.base_url, args.model, args.api_key)
    rendered = json.dumps(summary, indent=2, ensure_ascii=False)
    print(rendered)
    if args.output is not None:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    if not summary["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
