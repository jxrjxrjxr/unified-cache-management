#
# MIT License
#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
"""Protect EngineCore shutdown during initialization on vLLM >= 0.24.

``EngineCore.__init__`` creates ``self.model_executor`` (which spawns worker
processes) before initializing KV caches and the scheduler.  A KV connector
that raises during ``Scheduler(...)`` therefore leaves live workers behind
while the ``engine_core = EngineCoreProc(...)`` assignment never completes, so
``run_engine_core`` sees ``engine_core is None`` and its ``finally`` block
skips ``engine_core.shutdown()``.

Worker reaping is then left to garbage collection of the half-built engine.
From 0.24 onwards that path can block indefinitely: the parent waits in
``waitpid`` while the workers stay in ``ppoll``, so the process never exits and
device memory is never released.

This patch closes the gap by shutting the executor down explicitly before the
original exception propagates.
"""

import signal
import threading
from types import FunctionType

from ucm.integration.vllm.patch.utils import patch_or_inject, when_imported
from ucm.logger import init_logger

logger = init_logger(__name__)

_ENGINE_HANDLER = (
    "vllm.v1.engine.core.EngineCoreProc.run_engine_core.<locals>.signal_handler"
)
_GRAPH_HANDLER = "torch_npu.dynamo.npugraph_ex._signal_handler"


def _handler_name(handler):
    if isinstance(handler, FunctionType):
        return f"{handler.__module__}.{handler.__qualname__}"
    if isinstance(handler, signal.Handlers):
        return handler.name
    return type(handler).__name__


def _restore_engine_signals(engine, saved):
    config = getattr(engine, "vllm_config", None)
    parallel = getattr(config, "parallel_config", None)
    tp = getattr(parallel, "tensor_parallel_size", None)
    executor = type(getattr(engine, "model_executor", None)).__name__

    # In TP1 the worker loads npugraph_ex in the EngineCore process. Its handler
    # ignores the signal after graph cleanup, bypassing EngineCore shutdown.
    for signum, original in saved.items():
        before = _handler_name(original)
        after = _handler_name(signal.getsignal(signum))
        restore = (
            tp == 1
            and executor == "UniProcExecutor"
            and before == _ENGINE_HANDLER
            and after == _GRAPH_HANDLER
        )
        if restore:
            signal.signal(signum, original)
        logger.info(
            "EngineCore %s before=%s after=%s restored=%s tp=%s executor=%s",
            signum.name,
            before,
            after,
            restore,
            tp,
            executor,
        )


@when_imported("vllm.v1.engine.core")
def patch_engine_core_init(mod):
    engine_core_cls = getattr(mod, "EngineCore", None)
    if engine_core_cls is None:
        return
    original = getattr(engine_core_cls, "__init__", None)
    if original is None:
        return

    def wrapped_init(self, *args, **kwargs):
        saved = {}
        if threading.current_thread() is threading.main_thread():
            for signum in (signal.SIGTERM, signal.SIGINT):
                saved[signum] = signal.getsignal(signum)

        try:
            original(self, *args, **kwargs)
        except BaseException:
            executor = getattr(self, "model_executor", None)
            shutdown = getattr(executor, "shutdown", None) if executor else None
            if callable(shutdown):
                logger.error(
                    "EngineCore init failed after the executor started; shutting "
                    "down workers so the engine process can exit."
                )
                try:
                    shutdown()
                except Exception:
                    logger.exception(
                        "Executor shutdown failed while handling an EngineCore "
                        "init failure."
                    )
            raise

        if saved:
            _restore_engine_signals(self, saved)

    patch_or_inject(engine_core_cls, "__init__", wrapped_init)
    logger.info("UCM patched EngineCore.__init__ for startup-failure worker shutdown")
