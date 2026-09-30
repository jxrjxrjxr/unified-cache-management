"""CPU contract checks; HTTP doubles stand in for the two NPU services."""

import contextlib
import importlib.util
import io
import json
import socket
import sys
import tempfile
import threading
import time
import types
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import patch

import numpy as np
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

sys.path.insert(0, str(Path(__file__).parent))
import benchmark


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def connector_class():
    @dataclass
    class Metadata:
        request_meta: dict = field(default_factory=dict)

    native = types.ModuleType("ucm.integration.vllm.ucm_connector")
    native.UCMDirectConnector = object
    native.UCMConnectorMetadata = Metadata
    spec = importlib.util.spec_from_file_location(
        "e007_under_test", benchmark.ROOT / "ucm/integration/vllm/e007_connector.py"
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {native.__name__: native, spec.name: module}):
        spec.loader.exec_module(module)
    return module.E007Connector


class ConnectorTests(unittest.TestCase):
    def test_receive_order_and_all_rank_keys(self):
        cls = connector_class()
        for enabled in (False, True):
            for rank in range(4):
                c = cls.__new__(cls)
                c.tp_rank, c.tp_size, c.prefetch = rank, 4, enabled
                c.request_hasher = lambda key: (key, rank)
                c._lock, c._completed, c._error = threading.Lock(), set(), None
                c.store = types.SimpleNamespace(lookup_on_prefix=lambda keys: len(keys)-1)
                order, calls = [], [0]

                def event(context, name, **fields):
                    order.append(name)
                    if name == "state":
                        calls[0] += 1
                    return {"failed": False, "p_started": True,
                            "p_done": calls[0] >= 2}

                c._event = event
                loads = []
                c._load = lambda keys, blocks: loads.append((keys, blocks, calls[0]))
                c._receive("r", dict(id="r", keys=[b"a", b"b"], blocks=[7, 8], prefix=1))
                self.assertIsNone(c._error)
                self.assertEqual(c._completed, {"r"})
                self.assertEqual(loads[0][2], 1 if enabled else 2)
                self.assertEqual(loads[1][2], 2)
                expected = b"a" if rank == 0 else (b"a", rank)
                self.assertEqual(loads[0][0], [expected])
                self.assertLess(order.index("prefix_done"), order.index("visible"))
                self.assertLess(order.index("visible"), order.index("ready"))

    def test_resume_after_async_receive(self):
        cls = connector_class()
        c = cls.__new__(cls)
        c.side, c.block_size = "d", 128
        c._contexts = {"r": {"keys": [b"a", b"b"]}}
        request = types.SimpleNamespace(request_id="r")
        self.assertEqual(c.get_num_new_matched_tokens(request, 0), (256, True))
        self.assertEqual(c.get_num_new_matched_tokens(request, 256), (0, False))

    def test_physical_load_finishes_before_return(self):
        cls = connector_class()
        c = cls.__new__(cls)
        order = []
        c.kv_cache_layout = types.SimpleNamespace(
            extract_block_addrs=lambda blocks: np.array([[10, 20]], dtype=np.uint64))
        c.store = types.SimpleNamespace(
            load_data=lambda *args: order.append("load") or 5,
            wait=lambda task: order.append(("wait", task)))
        c._load([b"a"], [1])
        self.assertEqual(order, ["load", ("wait", 5)])

    def test_failure_keeps_receive_unfinished(self):
        cls = connector_class()
        c = cls.__new__(cls)
        c.tp_rank, c.tp_size, c.prefetch = 0, 4, True
        c._lock, c._completed, c._error = threading.Lock(), set(), None
        c.store = types.SimpleNamespace(lookup_on_prefix=lambda keys: len(keys)-1)
        c._event = lambda *args, **kwargs: {"failed": True}
        c._receive("r", dict(id="r", keys=[b"a"], blocks=[1], prefix=1))
        self.assertIsInstance(c._error, RuntimeError)
        self.assertEqual(c._completed, set())

    def test_producer_publishes_after_backend_visibility(self):
        cls = connector_class()
        c = cls.__new__(cls)
        c.side, c.tp_rank, c.tp_size, c.enable_event_sync = "p", 0, 4, True
        order, lookups = [], [0]
        dispatch = types.SimpleNamespace(dump_block_ids=([b"a"], [1]))
        c._get_connector_metadata = lambda: types.SimpleNamespace(
            request_meta={"r": dispatch}, contexts={"r": {"id": "r"}})
        c.device = types.SimpleNamespace(
            synchronize=lambda: order.append("compute_sync"),
            destroy_event_handles=lambda: order.append("destroy_event"))
        c._get_dump_event_handle = lambda: 7
        c.kv_cache_layout = types.SimpleNamespace(
            extract_block_addrs=lambda blocks: np.array([[10, 20]], dtype=np.uint64))

        def lookup(keys):
            lookups[0] += 1
            order.append("lookup")
            return 0 if lookups[0] >= 2 else -1

        c.store = types.SimpleNamespace(
            dump_data=lambda *args: order.append("dump") or 1,
            wait=lambda task: order.append("wait"), lookup_on_prefix=lookup)
        c._event = lambda context, event: order.append(event)
        c.wait_for_save()
        self.assertEqual(order, ["compute_sync", "p_compute_done", "dump", "wait",
                                 "destroy_event", "lookup", "lookup", "p_saved"])


class BatchTests(unittest.TestCase):
    def test_setup_failure_has_stage_and_compact_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = io.StringIO()
            argv = ["benchmark.py", "--worker", "--mode", "off", "--output", tmp]
            with patch.object(sys, "argv", argv), \
                 patch("transformers.AutoTokenizer.from_pretrained", side_effect=OSError("model files")), \
                 contextlib.redirect_stdout(output):
                result = benchmark.main()
            self.assertEqual(result, 1)
            self.assertIn("E007 mode=off ok=0 stage=tokenizer n=0", output.getvalue())
            self.assertIn("FLAG E007_OSERROR", output.getvalue())
            self.assertTrue((Path(tmp) / "failure.txt").exists())

    def test_mode_mismatch_flag(self):
        events = benchmark.Events("off")
        state = events.record(dict(id="r", event="allocated", rank=0, prefetch=True))
        self.assertTrue(state["failed"])

    def test_full_llmperf_http_path_both_modes(self):
        # Real HTTP and the unchanged LLMPerf client; only P/D hardware is doubled.
        for mode in ("off", "on"):
            events = benchmark.Events(mode)
            app = FastAPI()
            counts = {"p": 0, "d": 0}

            @app.get("/{side}/health")
            async def health(side: str):
                return {}

            @app.post("/p/v1/completions")
            async def producer(request: Request):
                body = await request.json()
                counts["p"] += 1
                rid = body["kv_transfer_params"]["e007"]["id"]
                for rank in range(4):
                    events.record(dict(id=rid, event="p_start", rank=rank))
                if mode == "on" and not rid.startswith("seed_"):
                    for rank in range(4):
                        events.record(dict(id=rid, event="prefix_start", rank=rank))
                        events.record(dict(id=rid, event="prefix_done", rank=rank))
                for rank in range(4):
                    events.record(dict(id=rid, event="p_compute_done", rank=rank))
                    events.record(dict(id=rid, event="p_saved", rank=rank))
                return {"choices": [{"text": "Storage"}]}

            @app.post("/d/v1/completions")
            async def decoder(request: Request):
                body = await request.json()
                counts["d"] += 1
                rid = body["kv_transfer_params"]["e007"]["id"]

                async def stream():
                    import asyncio
                    for rank in range(4):
                        events.record(dict(id=rid, event="allocated", rank=rank,
                                           prefetch=mode == "on"))
                    while not events.record(dict(id=rid, event="state"))["p_done"]:
                        await asyncio.sleep(0.001)
                    for rank in range(4):
                        if mode == "off":
                            events.record(dict(id=rid, event="prefix_start", rank=rank))
                            events.record(dict(id=rid, event="prefix_done", rank=rank))
                        events.record(dict(id=rid, event="visible", rank=rank))
                        events.record(dict(id=rid, event="ready", rank=rank))
                    # Exceed the Windows 3.12 monotonic clock tick used by
                    # the unchanged LLMPerf client in this HTTP double.
                    await asyncio.sleep(0.025)
                    yield 'data: {"choices":[{"text":"Storage works."}]}\n\n'
                    yield 'data: [DONE]\n\n'

                return StreamingResponse(stream(), media_type="text/event-stream")

            port = free_port()
            server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port,
                                                   log_level="error", access_log=False))
            thread = threading.Thread(target=server.run, daemon=True)
            thread.start()
            deadline = time.monotonic() + 5
            while not server.started and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(server.started)
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    args = types.SimpleNamespace(mode=mode, output=tmp, model="double",
                                                 p=f"http://127.0.0.1:{port}/p",
                                                 d=f"http://127.0.0.1:{port}/d", port=free_port())
                    cases = {str(i): [i+10] * 4097 for i in range(6)}
                    with patch.object(benchmark, "Events", return_value=events), \
                         patch.object(benchmark, "fixed_cases", return_value=cases), \
                         patch("transformers.AutoTokenizer.from_pretrained", return_value=None), \
                         contextlib.redirect_stdout(io.StringIO()):
                        benchmark.run(args)
                    self.assertEqual(counts, {"p": 12, "d": 6})
                    import csv
                    with (Path(tmp) / (mode + ".csv")).open() as file:
                        rows = list(csv.DictReader(file))
                    self.assertEqual(len(rows), 1)
                    self.assertEqual(len(rows[0]), 7)
                    self.assertEqual(rows[0]["n"], "5")
                    self.assertEqual(float(rows[0]["early_ranks"]), 4 if mode == "on" else 0)
            finally:
                server.should_exit = True
                thread.join(timeout=3)


if __name__ == "__main__":
    unittest.main()
