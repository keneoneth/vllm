"""Four existing changed-input graph checks for a host-guard-only native delta."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

parser = argparse.ArgumentParser()
parser.add_argument('--native-sha256', required=True)
args = parser.parse_args()
HERE = Path(__file__).resolve().parent
import amdsmi
amdsmi.amdsmi_init()
import pytest
import torch
import vllm
from vllm.config import VllmConfig, set_current_vllm_config

native = Path(vllm.__file__).parent / '_rocm_C.abi3.so'
assert hashlib.sha256(native.read_bytes()).hexdigest() == args.native_sha256
source = HERE / 'test_w8a8_blockscale_skinny.py'
assert hashlib.sha256(source.read_bytes()).hexdigest() == '73825af97e8018897dbd1d8ec678025d043a37756aea97efa978be20397aa14e'
spec = importlib.util.spec_from_file_location('r6_positive_graph_tests', source)
tests = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = tests
spec.loader.exec_module(tests)
config = VllmConfig()
props = torch.cuda.get_device_properties(0)
torch.manual_seed(20261211)
rows = []
with set_current_vllm_config(config):
    for label, m, n, k, native_expected, backend in [
        ('BF16', 6, 1536, 4096, True, tests.AiterFp8BlockLinearKernel),
        ('PackedFP8', 7, 4096, 8192, True, tests.AiterFp8BlockLinearKernel),
        ('Direct_generic_original', 8, 1536, 8192, True, tests.TritonFp8BlockLinearKernel),
        ('Original_AITER_fallback', 6, 4096, 12288, False, tests.AiterFp8BlockLinearKernel),
    ]:
        metadata = tests._select_native_launch_config(m=m,n=n,k=k,
            launch_budget=props.multi_processor_count,lds_capacity=props.shared_memory_per_block)
        with pytest.MonkeyPatch.context() as mp:
            tests.test_gfx1151_skinny_provider_graph_replay_preserves_dispatch_and_math(
                config, mp, m, k, native_expected, n, backend)
        torch.cuda.synchronize()
        row = {'label': label, 'm': m, 'n': n, 'k': k,
               'native_expected': native_expected, 'original_provider': backend.__name__,
               'AUTO_metadata': metadata, 'status': 'PASS_EXISTING_CHANGED_INPUT_GRAPH_STORAGE_AND_MATH'}
        rows.append(row)
        print('GRAPH_RESULT', json.dumps(row), flush=True)
result = {'status': 'PASS_4_POSITIVE_CHANGED_INPUT_GRAPH_PATHS',
          'native_sha256': args.native_sha256, 'tests_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
          'cases': rows, 'new_tolerances_or_timing': False}
(HERE / 'after-positive-graphs.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result), flush=True)
