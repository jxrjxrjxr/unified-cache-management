"""E007: receive an existing prefix while the producer computes new tokens."""

import threading
import time
from dataclasses import dataclass, field

import httpx
import numpy as np

from ucm.integration.vllm.ucm_connector import (
    UCMConnectorMetadata,
    UCMDirectConnector,
)


@dataclass
class E007Metadata(UCMConnectorMetadata):
    contexts: dict[str, dict] = field(default_factory=dict)
    receives: dict[str, dict] = field(default_factory=dict)


class E007Connector(UCMDirectConnector):
    """Reuse native block hashes/layout/storage; add one D receiver thread."""

    def __init__(self, vllm_config, role, kv_cache_config=None) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        options = self.launch_config["e007"]
        self.side = options["role"]
        self.prefetch = options["prefetch"]
        if self.side not in ("p", "d") or type(self.prefetch) is not bool:
            raise ValueError("E007_CONFIG: role=p/d and boolean prefetch required")
        if self.is_mla or self.tp_size != 4:
            raise ValueError("E007_LAYOUT: GQA with TP=4 required")
        if vllm_config.parallel_config.pipeline_parallel_size != 1:
            raise ValueError("E007_LAYOUT: pipeline_parallel_size=1 required")
        store_config = self.connector_configs[0]["ucm_connector_config"]
        if not store_config.get("cache_load_backend_only"):
            raise ValueError("E007_STORE: cache_load_backend_only=true required")
        self.control = httpx.Client(
            base_url=options["control_url"], timeout=5, trust_env=False
        )
        self._contexts = {}
        self._receives = {}
        self._allocated = set()
        self._completed = set()
        self._lock = threading.Lock()
        self._receiver = None
        self._error = None

    def _event(self, context: dict, event: str, **fields) -> dict:
        response = self.control.post(
            "/event",
            json=dict(
                id=context["id"],
                event=event,
                rank=self.tp_rank % self.tp_size,
                **fields,
            ),
        )
        response.raise_for_status()
        return response.json()

    def get_num_new_matched_tokens(
        self, request, num_computed_tokens: int
    ) -> tuple[int, bool]:
        previous = self._contexts.get(request.request_id)
        if self.side == "d" and previous is not None:
            target = len(previous["keys"]) * self.block_size
            if num_computed_tokens >= target:
                return 0, False
            if num_computed_tokens == 0:
                return target, True
        context = (request.kv_transfer_params or {}).get("e007")
        if not context or num_computed_tokens:
            raise ValueError("E007_REQUEST: use the fixed batch with prefix caching off")
        self._contexts[request.request_id] = dict(context)
        if self.side == "p":
            result = super().get_num_new_matched_tokens(request, num_computed_tokens)
            if result[0] != context["prefix_tokens"]:
                raise RuntimeError("E007_P_HIT: prefix lookup differs from the sample")
            return result
        # Promise full blocks; vLLM keeps the request in WAITING_FOR_REMOTE_KVS.
        # The final partial block is computed by D after the receive completes.
        target = (request.num_prompt_tokens - 1) // self.block_size
        keys = self.generate_hash(
            self.block_size, request.prompt_token_ids, self._seed
        )
        prefix = context["prefix_tokens"] // self.block_size
        deadline = time.monotonic() + 10
        while (
            self.store.lookup_on_prefix(keys) + 1 < prefix
            and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        if self.store.lookup_on_prefix(keys) + 1 != prefix:
            raise RuntimeError("E007_D_HIT: use a fresh cache directory for each group")
        self._contexts[request.request_id].update(keys=keys[:target], prefix=prefix)
        return target * self.block_size, True

    def update_state_after_alloc(
        self, request, blocks, num_external_tokens: int
    ) -> None:
        if self.side == "d" and request.request_id not in self._allocated:
            context = dict(self._contexts[request.request_id])
            target = len(context["keys"])
            context["blocks"] = list(blocks.get_block_ids()[0][:target])
            if len(context["blocks"]) != target:
                raise RuntimeError("E007_ALLOC: full receive buffer required")
            self._receives[request.request_id] = context
            self._allocated.add(request.request_id)

    def build_connector_meta(self, scheduler_output) -> E007Metadata:
        meta = (
            super().build_connector_meta(scheduler_output)
            if self.side == "p"
            else UCMConnectorMetadata()
        )
        contexts = {rid: self._contexts[rid] for rid in meta.request_meta}
        receives, self._receives = self._receives, {}
        for rid in scheduler_output.finished_req_ids:
            self._contexts.pop(rid, None)
            self._allocated.discard(rid)
        return E007Metadata(meta.request_meta, contexts, receives)

    def _rank_keys(self, keys: list[bytes]) -> list[bytes]:
        if self.tp_rank % self.tp_size:
            return [self.request_hasher(key) for key in keys]
        return list(keys)

    def _load(self, keys: list[bytes], blocks: list[int]) -> None:
        if keys:
            ptrs = self.kv_cache_layout.extract_block_addrs(blocks)
            ptrs = np.ascontiguousarray(ptrs.reshape(len(blocks), -1))
            task = self.store.load_data(keys, [0] * len(keys), ptrs)
            # Keep the addresses owned until the physical transfer finishes.
            self.store.wait(task)

    def start_load_kv(self, forward_context, **kwargs) -> None:
        if self._error:
            raise RuntimeError("E007_RECEIVE: inspect D log") from self._error
        meta = self._get_connector_metadata()
        if self.side == "p":
            for rid, dispatch in meta.request_meta.items():
                keys, blocks = dispatch.load_block_ids
                self._load(self._rank_keys(keys), blocks)
                self._event(meta.contexts[rid], "p_start")
            return
        for rid, context in meta.receives.items():
            if self._receiver is not None and self._receiver.is_alive():
                raise RuntimeError("E007_SERIAL: one request at a time required")
            self._receiver = threading.Thread(
                target=self._receive,
                args=(rid, context),
                daemon=True,
                name="e007-receive",
            )
            self._receiver.start()

    def _receive(self, rid: str, context: dict) -> None:
        try:
            keys = self._rank_keys(context["keys"])
            blocks, prefix = context["blocks"], context["prefix"]
            deadline = time.monotonic() + 35
            while self.store.lookup_on_prefix(keys[:prefix]) + 1 < prefix:
                if time.monotonic() >= deadline:
                    raise TimeoutError("E007_SEED: prefix files required on all ranks")
                time.sleep(0.01)
            self._event(context, "allocated", prefetch=self.prefetch)
            prefix_loaded = False
            while time.monotonic() < deadline:
                state = self._event(context, "state")
                if state["failed"]:
                    raise RuntimeError("E007_PEER: producer or proxy failed")
                if not prefix_loaded and (
                    state["p_done"] or (self.prefetch and state["p_started"])
                ):
                    if self.store.lookup_on_prefix(keys[:prefix]) + 1 != prefix:
                        raise RuntimeError("E007_PREFIX: rank prefix files required")
                    self._event(context, "prefix_start")
                    self._load(keys[:prefix], blocks[:prefix])
                    self._event(context, "prefix_done")
                    prefix_loaded = True
                if prefix_loaded and state["p_done"]:
                    # Cache.Wait confirms host staging. Lookup confirms the
                    # asynchronous Posix backend has committed all rank files.
                    if self.store.lookup_on_prefix(keys) + 1 == len(keys):
                        self._event(context, "visible")
                        self._load(keys[prefix:], blocks[prefix:])
                        self._event(context, "ready")
                        with self._lock:
                            self._completed.add(rid)
                        return
                time.sleep(0.002)
            raise TimeoutError("E007_VISIBLE: receive deadline reached")
        except Exception as error:
            self._error = error
            try:
                self._event(context, "failed", detail=str(error))
            except Exception:
                pass

    def wait_for_save(self) -> None:
        if self.side != "p":
            return
        meta = self._get_connector_metadata()
        if meta.request_meta:
            self.device.synchronize()
        for rid, dispatch in meta.request_meta.items():
            self._event(meta.contexts[rid], "p_compute_done")
            keys, blocks = dispatch.dump_block_ids
            if keys:
                keys = self._rank_keys(keys)
                ptrs = self.kv_cache_layout.extract_block_addrs(blocks)
                ptrs = np.ascontiguousarray(ptrs.reshape(len(blocks), -1))
                event = self._get_dump_event_handle()
                task = self.store.dump_data(keys, [0] * len(keys), ptrs, event)
                self.store.wait(task)
                if self.enable_event_sync:
                    self.device.destroy_event_handles()
                deadline = time.monotonic() + 35
                while self.store.lookup_on_prefix(keys) + 1 < len(keys):
                    if time.monotonic() >= deadline:
                        raise TimeoutError("E007_P_FILE: backend commit deadline reached")
                    time.sleep(0.002)
            self._event(meta.contexts[rid], "p_saved")

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        if self._error:
            raise RuntimeError("E007_RECEIVE: inspect D log") from self._error
        with self._lock:
            completed, self._completed = self._completed, set()
        return set(), completed

    def shutdown(self) -> None:
        if self._receiver is not None:
            self._receiver.join()
        self.control.close()
