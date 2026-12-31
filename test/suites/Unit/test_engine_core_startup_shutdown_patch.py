"""Exercise the EngineCore patch without importing vLLM or initializing an NPU."""

import importlib.util
import logging
import signal
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


def load_patch():
    # The native logger and the vLLM import hook are unavailable on CPU-only hosts.
    utils = SimpleNamespace(
        when_imported=lambda _: lambda fn: fn, patch_or_inject=setattr
    )
    modules = {
        "ucm.integration.vllm.patch.utils": utils,
        "ucm.logger": SimpleNamespace(init_logger=logging.getLogger),
    }
    path = (
        Path(__file__).parents[3]
        / "ucm/integration/vllm/patch/engine_core_startup_shutdown_patch.py"
    )
    spec = importlib.util.spec_from_file_location("engine_core_patch", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module


def engine_handler(signum, frame):
    pass


engine_handler.__module__ = "vllm.v1.engine.core"
engine_handler.__qualname__ = "EngineCoreProc.run_engine_core.<locals>.signal_handler"


def _signal_handler(signum, frame):
    pass


_signal_handler.__module__ = "torch_npu.dynamo.npugraph_ex"


class UniProcExecutor:
    pass


class TestEngineCoreShutdown(unittest.TestCase):
    def setUp(self):
        self.module = load_patch()
        self.handlers = {signal.SIGTERM: engine_handler, signal.SIGINT: engine_handler}
        self.module.signal = SimpleNamespace(
            SIGTERM=signal.SIGTERM,
            SIGINT=signal.SIGINT,
            Handlers=signal.Handlers,
            getsignal=Mock(side_effect=self.handlers.get),
            signal=Mock(side_effect=self.handlers.__setitem__),
        )

    def initialize(self, overrides, *, tp=1, executor=None, fail=False):
        handlers = self.handlers

        class EngineCore:
            def __init__(self):
                self.model_executor = executor or UniProcExecutor()
                self.vllm_config = SimpleNamespace(
                    parallel_config=SimpleNamespace(tensor_parallel_size=tp)
                )
                handlers.update(overrides)
                if fail:
                    raise RuntimeError("startup failed")

        self.module.patch_engine_core_init(SimpleNamespace(EngineCore=EngineCore))
        EngineCore()

    def test_restores_both_engine_handlers(self):
        overrides = {signal.SIGTERM: _signal_handler, signal.SIGINT: _signal_handler}
        with self.assertLogs(self.module.logger, level="INFO") as logs:
            self.initialize(overrides)
        for signum in overrides:
            self.assertIs(self.handlers[signum], engine_handler)
            self.assertTrue(any(signum.name in line for line in logs.output))

    def test_only_restores_the_known_transition(self):
        for unknown in (signal.SIG_DFL, signal.SIG_IGN, lambda *_: None):
            with self.subTest(unknown=unknown):
                self.handlers[signal.SIGTERM] = engine_handler
                self.handlers[signal.SIGINT] = unknown
                self.initialize(
                    {signal.SIGTERM: unknown, signal.SIGINT: _signal_handler}
                )
                self.assertIs(self.handlers[signal.SIGTERM], unknown)
                self.assertIs(self.handlers[signal.SIGINT], _signal_handler)
        self.module.signal.signal.assert_not_called()

    def test_handles_signals_independently(self):
        self.initialize({signal.SIGINT: _signal_handler})
        self.module.signal.signal.assert_called_once_with(signal.SIGINT, engine_handler)

    def test_skips_multi_rank_and_other_executors(self):
        overrides = {signal.SIGTERM: _signal_handler}
        self.initialize(overrides, tp=2)
        self.handlers[signal.SIGTERM] = engine_handler
        self.initialize(overrides, executor=object())
        self.module.signal.signal.assert_not_called()

    def test_skips_background_thread(self):
        overrides = {signal.SIGTERM: _signal_handler}
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(self.initialize, overrides).result()
        self.module.signal.getsignal.assert_not_called()
        self.module.signal.signal.assert_not_called()

    def test_restore_failure_does_not_trigger_init_cleanup(self):
        executor = UniProcExecutor()
        executor.shutdown = Mock()
        self.module.signal.signal.side_effect = OSError("signal restore failed")
        with self.assertNoLogs(self.module.logger, level="ERROR"):
            with self.assertRaisesRegex(OSError, "signal restore failed"):
                self.initialize({signal.SIGTERM: _signal_handler}, executor=executor)
        executor.shutdown.assert_not_called()

    def test_failed_init_still_reaps_executor_and_reraises(self):
        executor = Mock()
        overrides = {signal.SIGTERM: _signal_handler}
        with self.assertLogs(self.module.logger, level="ERROR"):
            with self.assertRaisesRegex(RuntimeError, "startup failed"):
                self.initialize(overrides, executor=executor, fail=True)
        executor.shutdown.assert_called_once_with()
