"""Run the canonical provider benchmark with synchronized wall timing only.

Only bench_graph_calls is replaced. Selection, weights, correctness, graph
capture and replay counts remain controlled by the original benchmark.
"""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import time

parser=argparse.ArgumentParser(add_help=False)
parser.add_argument('--benchmark-path',type=Path,required=True)
parser.add_argument('--wall-protocol-metadata',type=Path,required=True)
args,benchmark_args=parser.parse_known_args()

import amdsmi
amdsmi.amdsmi_init()
import torch
spec=importlib.util.spec_from_file_location('canonical_skinny_benchmark',args.benchmark_path)
module=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=module
spec.loader.exec_module(module)

def bench_graph_calls_wall(calls,*,replays):
    warmup_stream=torch.cuda.Stream()
    warmup_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup_stream):
        for _ in range(3):
            for fn in calls: fn()
    torch.cuda.current_stream().wait_stream(warmup_stream)
    torch.accelerator.synchronize()
    graph=module.capture_calls(calls)
    for _ in range(3): graph.replay()
    torch.accelerator.synchronize()
    start=time.perf_counter_ns()
    for _ in range(replays): graph.replay()
    torch.cuda.current_stream().synchronize()
    elapsed_us=(time.perf_counter_ns()-start)/1000
    if elapsed_us<=0: raise RuntimeError('non-positive synchronized wall interval')
    return elapsed_us/(len(calls)*replays)

module.bench_graph_calls=bench_graph_calls_wall
props=torch.cuda.get_device_properties(0)
import vllm
native_hashes={}
for native in sorted(Path(vllm.__file__).parent.glob('*.so')):
    with native.open('rb') as handle:
        native_hashes[native.name]=hashlib.file_digest(handle,'sha256').hexdigest()
with args.benchmark_path.open('rb') as handle:
    benchmark_sha=hashlib.file_digest(handle,'sha256').hexdigest()
meta=dict(timing_protocol='synchronized_wall_perf_counter_ns',
          timing_unit='microseconds_per_captured_call',
          benchmark_path=str(args.benchmark_path),benchmark_sha256=benchmark_sha,
          python=platform.python_version(),vllm_module=vllm.__file__,
          vllm_version=vllm.__version__,native_hashes=native_hashes,
          environment={name:os.environ.get(name) for name in
                       ('VLLM_DISABLED_KERNELS','VLLM_ROCM_USE_AITER',
                        'VLLM_ROCM_USE_AITER_LINEAR','VLLM_AMDSMI_PREINIT')},
          dependencies={name:importlib.metadata.version(name) for name in
                        ('torch','triton','amd-aiter','ray','transformers')},
          gpu=props.name,arch=props.gcnArchName,cu=props.multi_processor_count,
          lds=props.shared_memory_per_block,benchmark_arguments=benchmark_args,
          capture_and_replay_pattern='unchanged canonical benchmark',
          timed_host_replay_launch_overhead_included=True,
          amdsmi_preinit=True)
args.wall_protocol_metadata.write_text(json.dumps(meta,indent=2)+'\n')
print('WALL_PROTOCOL '+json.dumps(meta,sort_keys=True),flush=True)
sys.argv=[str(args.benchmark_path),*benchmark_args]
module.main()
