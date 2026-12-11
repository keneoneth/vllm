# Review integration evidence for 1cd94392

This small bundle records the docs/test-only review update `1cd94392142cc22774ebd13a702be0c68ed690f9` over measured source `e256e3f01f458c7d56c486e0d69ed247913e511f` (base `700f104e3302b695ca874ec234de6ae1fc150bc8`). Production `vllm/`, `csrc/`, `CMakeLists.txt` and `benchmarks/` Git objects are identical. The four-file diff adds the eligibility documentation and real integration tests, and restores two other test files exactly to base by removing the new mock-only additions. No runtime version, image or performance rerun is attributed to this review commit.

Actual gfx1151 pytest result: **6 passed, 1 warning in 19.10s**. The tested core-test SHA256 is `547f4b2819123db7cf3067435a3324cbd21e2dd8981e3aa774b4fac4fab05731`, identical to committed bytes. The tests use real factory/config/backend objects, original weight preparation and quantizers, real tensors and actual numerical outputs; they do not replace capability methods or GEMMs with fakes. Three cases check AUTO/AITER/Triton selection. Three compare the independently selected original provider with the wrapper for protected AITER fallback, naturally untuned generic-Triton admission and original E8M0 fallback. Existing native comparisons use `rtol=atol=0.03`; unchanged fallback comparisons are exact. Existing graph/compile tests were retained, not rerun as part of these six cases.

The full all-files manual-stage precommit command passed with `SKIP` unset and no skipped hooks. `precommit.log` is byte-identical to the local raw log; its SHA256 is `d066e2690b3ab82cf119481adaecad9b07cd609917e74c1fc94d3f813814cefc`. Existing nonfailing allowlist advisories remain visible. `six-case-pytest.sanitized.log` retains the full output with only private filesystem prefixes replaced by placeholders. Import identity checks prove the pinned runtime source and matching Torch/C10 libraries were used; staging contained no Git `vllm` source that could shadow them. The historical embedded vLLM version string does not identify the actual source: use the recorded source, package, provider and native hashes.

The serving matrix, continuous candidate GSM8K and both full GPQA runs remain separate pending gates. These six tests establish neither full-model accuracy nor serving performance, independent replay kernel counts, or all-device support. Earlier 151/53/14-check and 385/231-shape evidence retains its own revisions and overlapping scope; no combined unique test count is asserted here.

## Reproduce the six cases

Use gfx1151 and the compatible pinned runtime identified in `integration-summary.json`, with its existing separate runtime compatibility module. Python 3.12.13 was deliberately retained for the matched runtime. The following portable form stages only the committed test file, initializes AMDSMI before importing vLLM, and runs the same six pytest cases with the original flags. Replace the generic runtime paths; do not point `RUNTIME_SOURCE` at a different checkout. This command is a portable equivalent of the recorded identity-checking entrypoint, not an additional recorded run.

```bash
repo=/path/to/vllm-checkout
export RUNTIME_SOURCE=/path/to/qualified/runtime-source
export RUNTIME_PYTHON=/path/to/qualified/venv/bin/python
stage=$(mktemp -d)
mkdir -p "$stage/tests/kernels/core"
git -C "$repo" show 1cd94392142cc22774ebd13a702be0c68ed690f9:tests/kernels/core/test_w8a8_blockscale_skinny.py > "$stage/tests/kernels/core/test_w8a8_blockscale_skinny.py"
cd "$stage"
PYTHONPATH="$RUNTIME_SOURCE" "$RUNTIME_PYTHON" - <<'PYTEST'
import hashlib
import os
from pathlib import Path
import sys
import amdsmi
amdsmi.amdsmi_init()
sys.path.insert(0, os.environ["RUNTIME_SOURCE"])
import pytest
import vllm
import vllm._rocm_C
from vllm.model_executor.kernels.linear.fp8 import rocm_gfx1151
assert Path(vllm.__file__).resolve().is_relative_to(Path(os.environ["RUNTIME_SOURCE"]).resolve())
assert hashlib.sha256(Path(vllm._rocm_C.__file__).read_bytes()).hexdigest() == "5cff75e55842b70b945f24f82c06573fca38c4949a47e3ec03729a93e10abf8d"
assert hashlib.sha256(Path(rocm_gfx1151.__file__).read_bytes()).hexdigest() == "2c139199102362d672763321c1b034814d6bc69fad7faec262cc215d0cd3f3d4"
assert hashlib.sha256(Path("tests/kernels/core/test_w8a8_blockscale_skinny.py").read_bytes()).hexdigest() == "547f4b2819123db7cf3067435a3324cbd21e2dd8981e3aa774b4fac4fab05731"
raise SystemExit(pytest.main([
    "--noconftest", "--confcutdir=tests/kernels/core", "-o", "addopts=",
    "-v", "-s", "--tb=short",
    "tests/kernels/core/test_w8a8_blockscale_skinny.py::test_gfx1151_factory_backends_prepare_and_compute_real_blockscale",
    "tests/kernels/core/test_w8a8_blockscale_skinny.py::test_gfx1151_factory_preserves_original_preparation_and_fallback",
]))
PYTEST
```

## Reproduce hooks and equivalence

Run in the checked-out review commit. The recorded `--offline` applies to the cached uv frontend; hooks were not skipped. A newly provisioned environment needs the same precommit environment available first.

```bash
git checkout 1cd94392142cc22774ebd13a702be0c68ed690f9
uvx --offline pre-commit run --show-diff-on-failure --color=never --all-files --hook-stage manual
git diff --exit-code e256e3f01f458c7d56c486e0d69ed247913e511f 1cd94392142cc22774ebd13a702be0c68ed690f9 -- vllm csrc CMakeLists.txt benchmarks
git diff --stat e256e3f01f458c7d56c486e0d69ed247913e511f 1cd94392142cc22774ebd13a702be0c68ed690f9
```

`integration-summary.json` maps the evidence to the cached reviewer concerns without resolving unfinished performance/accuracy requests. `production-equivalence.json` records exact Git objects and patch identity. `review-only.diff` is the exact measured-to-review docs/test delta. Verify included files with `sha256sum -c SHA256SUMS`.
