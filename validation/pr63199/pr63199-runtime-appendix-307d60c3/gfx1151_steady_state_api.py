"""API adapter for the separately validated gfx1151 runtime mitigation.

Install alongside the exact qualified phase9_runtime_guard_20261210 module.
This adapter is outside the #63199 production diff. API qualification is
required before using the resulting image for performance measurements.
"""

import functools
import os
from pathlib import Path

import phase9_runtime_guard_20261210 as runtime


class ApiRuntimeMitigationExtension(runtime.RuntimeMitigationExtension):
    def init_worker_extension(self):
        runtime.ROOT = Path(
            os.environ.get(
                "VLLM_GFX1151_RUNTIME_EVIDENCE_DIR", "/tmp/gfx1151-steady-state-runtime"
            )
        )
        runtime.RuntimeMitigationExtension.init_worker_extension(self)
        warmup = getattr(self, "_compile_or_warm_up_model", None)
        if not callable(warmup):
            raise RuntimeError("The qualified GPU worker warmup hook is unavailable")

        @functools.wraps(warmup)
        def warmup_and_arm(*args, **kwargs):
            result = warmup(*args, **kwargs)
            status = self.arm_runtime_mitigation()
            if not status["armed"] or status["live_expandable_segments"] is not False:
                raise RuntimeError("The steady-state runtime mitigation did not arm")
            runtime.event("api_warmup_completed_and_mitigation_armed", state=status)
            return result

        # Startup/profile/KV allocation/captures run through the original
        # implementation; the runtime transition happens only on its return.
        self._compile_or_warm_up_model = warmup_and_arm
