"""One E007 group: local PD proxy, six serial cases, repository LLMPerf."""

import argparse
import asyncio
import csv
import json
import math
import re
import statistics
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

ROOT = Path(__file__).resolve().parents[2]
FIELDS = ["mode", "n", "ttft_ms", "e2e_ms", "early_ranks", "wait_ms", "ok"]
PREFIX_TOKENS = 2048
INPUT_TOKENS = 4097
TP = 4


class Events:
    """Shared event table; timestamps come from this one process."""

    def __init__(self, mode):
        self.mode = mode
        self.rows = {}
        self.lock = threading.Lock()

    def record(self, payload):
        with self.lock:
            row = self.rows.setdefault(payload["id"], {})
            event, rank = payload["event"], str(payload.get("rank", -1))
            if event == "allocated" and payload["prefetch"] != (self.mode == "on"):
                row["failed"] = {rank: time.perf_counter()}
                row["detail"] = "E007_MODE: restart D with matching prefetch option"
            if event != "state":
                row.setdefault(event, {}).setdefault(rank, time.perf_counter())
                if "detail" in payload:
                    row["detail"] = payload["detail"]
            return dict(failed="failed" in row,
                        allocated=len(row.get("allocated", {})) == TP,
                        p_started=len(row.get("p_start", {})) == TP,
                        p_done="p_done" in row)

    def snapshot(self, rid):
        with self.lock:
            return json.loads(json.dumps(self.rows.get(rid, {})))


def summarize_case(events, rid, metrics, text):
    row = events.snapshot(rid)
    if "failed" in row:
        raise RuntimeError(row.get("detail", "E007_STREAM"))
    if "stream_done" not in row or not text:
        raise RuntimeError("E007_STREAM")
    for event in ("allocated", "p_start", "p_compute_done", "p_saved", "prefix_start",
                  "prefix_done", "visible", "ready"):
        if len(row.get(event, {})) != TP:
            raise RuntimeError("E007_RANKS:" + event)
    end = row["p_done"]["-1"]
    start = max(row["p_start"].values())
    if any(t < start for t in row["prefix_start"].values()):
        raise RuntimeError("E007_ORDER")
    compute_end = max(row["p_compute_done"].values())
    early = sum(t < compute_end for t in row["prefix_done"].values())
    if events.mode == "off" and any(t < end for t in row["prefix_start"].values()):
        raise RuntimeError("E007_BASELINE")
    ttft, e2e = metrics["ttft"], metrics["e2e_latency"]
    if not all(math.isfinite(v) and v > 0 for v in (ttft, e2e)):
        raise RuntimeError("E007_METRIC")
    return dict(ttft_ms=ttft * 1000, e2e_ms=e2e * 1000, early_ranks=early,
                wait_ms=max(0, max(row["ready"].values()) - end) * 1000)


def make_app(args, events, cases):
    app = FastAPI()

    @app.post("/event")
    async def event(request: Request):
        return events.record(await request.json())

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        rid = body["e007_id"]
        context = dict(id=rid, prefix_tokens=PREFIX_TOKENS)
        common = dict(model="e007", prompt=cases[rid], temperature=0,
                      ignore_eos=True, kv_transfer_params={"e007": context})

        async def stream():
            try:
                async with httpx.AsyncClient(timeout=40, trust_env=False) as client:
                    # D allocates real device blocks before P starts computing.
                    async with client.stream(
                        "POST", args.d + "/v1/completions",
                        json={**common, "stream": True, "max_tokens": 32},
                    ) as response:
                        response.raise_for_status()
                        deadline = time.monotonic() + 15
                        while True:
                            state = events.record(dict(id=rid, event="state"))
                            if state["failed"]:
                                raise RuntimeError("E007_MODE_OR_RECEIVE")
                            if state["allocated"]:
                                break
                            if time.monotonic() >= deadline:
                                raise TimeoutError("E007_ALLOC")
                            await asyncio.sleep(0.005)
                        p = await client.post(args.p + "/v1/completions",
                                              json={**common, "stream": False, "max_tokens": 1})
                        p.raise_for_status()
                        expected = p.json()["choices"][0]["text"]
                        if len(events.snapshot(rid).get("p_saved", {})) != TP:
                            raise RuntimeError("E007_P_SAVE")
                        events.record(dict(id=rid, event="p_done"))
                        output, done = "", False
                        async for line in response.aiter_lines():
                            if not line.startswith("data: "):
                                continue
                            if line[6:] == "[DONE]":
                                done = True
                                break
                            chunk = json.loads(line[6:])
                            if "error" in chunk:
                                raise RuntimeError("E007_D_STREAM:" + str(chunk["error"]))
                            for choice in chunk["choices"]:
                                content = choice.get("text", "")
                                output += content
                                if content:
                                    yield "data: " + json.dumps({"choices": [
                                        {"delta": {"content": content}}
                                    ]}) + "\n\n"
                        if not done or not expected or not output.startswith(expected):
                            raise RuntimeError("E007_OUTPUT")
                        events.record(dict(id=rid, event="stream_done"))
                        yield "data: [DONE]\n\n"
            except Exception as error:
                events.record(dict(id=rid, event="failed", detail=str(error)))
                yield "data: " + json.dumps({"error": {
                    "message": str(error), "code": "E007_REQUEST"
                }}) + "\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    return app


def fixed_cases(tokenizer):
    cases = {}
    filler = "The storage system keeps reusable context for the next request. "
    for i in range(6):
        prompt = f"Experiment sample {i}. " + filler * 1000
        # Render a complete chat first, then retain a fixed token prefix and the
        # real assistant-header suffix from that same rendering.
        prefix = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True,
            add_generation_prompt=False,
        )
        complete = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True,
            add_generation_prompt=True,
        )
        ending = prefix[-2:] + complete[len(prefix):]
        tail = tokenizer.encode("\nSummarize the storage system in one sentence.",
                                add_special_tokens=False) + ending
        cases[str(i)] = prefix[:INPUT_TOKENS - len(tail)] + tail
        if len(cases[str(i)]) != INPUT_TOKENS:
            raise ValueError("E007_TOKENS")
    return cases


def run(args):
    args.stage, args.completed = "imports", 0
    from transformers import AutoTokenizer

    sys.path.insert(0, str(ROOT / "test"))
    from common.llmperf.utils import common_metrics
    from common.llmperf.utils import openai_chat_completions_client as llmperf
    from common.llmperf.utils.models import RequestConfig

    llmperf.stream, llmperf.ignore_eos, llmperf.timeout = True, True, 45
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if (out / (args.mode + ".csv")).exists():
        raise RuntimeError("E007_OUTPUT_EXISTS")
    events = Events(args.mode)
    args.stage = "tokenizer"
    cases = fixed_cases(AutoTokenizer.from_pretrained(args.model, local_files_only=True))
    (out / "tokens.json").write_text(json.dumps(cases), encoding="utf-8")
    args.stage = "proxy"
    server = uvicorn.Server(uvicorn.Config(
        make_app(args, events, cases), host="127.0.0.1", port=args.port,
        log_level="error", access_log=False,
    ))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 5
    while not server.started:
        if not thread.is_alive() or time.monotonic() >= deadline:
            raise RuntimeError("E007_PROXY")
        time.sleep(0.01)
    records = []
    try:
        with httpx.Client(timeout=40, trust_env=False) as client:
            for side, url in (("p", args.p), ("d", args.d)):
                args.stage = "health_" + side
                client.get(url + "/health").raise_for_status()
            for rid, tokens in cases.items():
                args.stage = "seed_" + rid
                seed = client.post(args.p + "/v1/completions", json=dict(
                    model="e007", prompt=tokens[:PREFIX_TOKENS], max_tokens=1,
                    temperature=0, ignore_eos=True,
                    kv_transfer_params={"e007": dict(id="seed_" + rid, prefix_tokens=0)},
                ))
                seed.raise_for_status()
                args.stage = "measure_" + rid
                config = RequestConfig(
                    model="e007", prompt=("E007 fixed token input", INPUT_TOKENS),
                    sampling_params={"e007_id": rid, "max_tokens": 32, "temperature": 0},
                    openai_api_base=f"http://127.0.0.1:{args.port}/v1",
                )
                metrics, text, _ = llmperf.OpenAIChatCompletionsClient().llm_request(config)
                normalized = {"ttft": metrics[common_metrics.TTFT],
                              "e2e_latency": metrics[common_metrics.E2E_LAT]}
                record = summarize_case(events, rid, normalized, text)
                record.update(id=rid, text=text, llmperf=metrics)
                records.append(record)
                args.completed = max(0, len(records) - 1)
                (out / "requests.json").write_text(
                    json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
                )
        formal = records[1:]
        summary = dict(mode=args.mode, n=len(formal), ok=1)
        for key in ("ttft_ms", "e2e_ms", "early_ranks", "wait_ms"):
            summary[key] = round(statistics.median(r[key] for r in formal), 3)
        with (out / (args.mode + ".csv")).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerow(summary)
        print(f"E007 mode={args.mode} ok=1 stage=complete n=5 calls=18", flush=True)
        print(f"FLAGS ranks=4 output=1 early={summary['early_ranks']}", flush=True)
    finally:
        (out / "events.json").write_text(json.dumps(events.rows, indent=2), encoding="utf-8")
        server.should_exit = True
        thread.join(timeout=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("off", "on"), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="/mnt/model/Qwen2.5-14B-Instruct")
    parser.add_argument("--p", default="http://127.0.0.1:8100")
    parser.add_argument("--d", default="http://127.0.0.1:8200")
    parser.add_argument("--port", type=int, default=8300)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        try:
            run(args)
        except Exception as error:
            Path(args.output).mkdir(parents=True, exist_ok=True)
            (Path(args.output) / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
            stage = getattr(args, "stage", "setup")
            completed = getattr(args, "completed", 0)
            print(f"E007 mode={args.mode} ok=0 stage={stage} n={completed}", flush=True)
            match = re.search(r"E007_[A-Z_]+", str(error))
            flag = match[0] if match else "E007_" + type(error).__name__.upper()
            print("FLAG " + flag, flush=True)
            return 1
        return 0
    # A parent deadline bounds even a client whose stream keeps receiving data.
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "test.log").open("x", encoding="utf-8") as log:
        child = subprocess.Popen([sys.executable, __file__, *sys.argv[1:], "--worker"],
                                 stdout=log, stderr=subprocess.STDOUT)
        try:
            code = child.wait(timeout=240)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            child.terminate()
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=3)
            code = 2
            print(f"E007 mode={args.mode} ok=0 stage=deadline FLAG=E007_BUDGET")
    for line in (out / "test.log").read_text(encoding="utf-8").splitlines():
        if line.startswith(("E007 ", "FLAGS ", "FLAG ")):
            print(line)
    csv_path = out / (args.mode + ".csv")
    if code == 0 and csv_path.exists():
        print(csv_path.read_text(encoding="utf-8").strip())
    return code


if __name__ == "__main__":
    raise SystemExit(main())
