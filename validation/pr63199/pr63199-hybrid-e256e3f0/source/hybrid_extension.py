"""External H qualification adapter; exact common runtime lifecycle retained."""
import functools
from pathlib import Path

import gfx1151_steady_state_api as base
from hybrid_observer import install


class HybridQualificationExtension(base.ApiRuntimeMitigationExtension):
    def init_worker_extension(self):
        base.ApiRuntimeMitigationExtension.init_worker_extension(self)
        warmup = self._compile_or_warm_up_model

        @functools.wraps(warmup)
        def warmup_then_observe(*args, **kwargs):
            result = warmup(*args, **kwargs)
            root = Path(base.runtime.ROOT)  # exact root already set by common adapter
            install(self, root / f"hybrid-transition-rank{int(self.rank)}.json")
            return result

        self._compile_or_warm_up_model = warmup_then_observe
