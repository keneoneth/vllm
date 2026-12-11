"""Exact host-bound regressions and616 metadata rows; no timing or huge tensor."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

p = argparse.ArgumentParser(); p.add_argument('--mode', choices=['before', 'after'], required=True); args = p.parse_args()
ROOT = Path(__file__).resolve().parent
import amdsmi
amdsmi.amdsmi_init()
import torch
import vllm
assert hashlib.sha256((ROOT / 'test_w8a8_blockscale_skinny.py').read_bytes()).hexdigest() == '73825af97e8018897dbd1d8ec678025d043a37756aea97efa978be20397aa14e'
spec = importlib.util.spec_from_file_location('index_guard_tests', ROOT / 'test_w8a8_blockscale_skinny.py')
tests = importlib.util.module_from_spec(spec); sys.modules[spec.name] = tests; spec.loader.exec_module(tests)
native = Path(vllm.__file__).parent / '_rocm_C.abi3.so'
native_sha = hashlib.sha256(native.read_bytes()).hexdigest()
if args.mode == 'before':
    assert native_sha == '891ad67085e0f448d48230cf13bdb946df936fa2fc69b3d0fda00188499ae17f'
cases = [(8,1<<29,128,20,r'M\*N'),(8,128,1<<29,20,r'M\*K'),
    (1,1<<20,1<<25,20,'block scale count'),(1,128,(1<<31)-128,20,'K loop'),
    (1,128,128,(1<<31)-1,'persistent grid stride'),(1,128,128,1<<31,'launch budget')]
results = []
for case in cases:
    try:
        tests.test_native_metadata_rejects_int_index_overflow(*case)
    except BaseException as error:
        if args.mode == 'after': raise
        control = case[3] == 1<<31
        assert ('invalid skinny launch dimensions' in str(error)) if control else ('DID NOT RAISE' in str(error))
        results.append({'kind':'metadata','case':case,'unsafe_accept_before':not control,
                        'existing_rejection_message_control':control,'observed':type(error).__name__+': '+str(error)})
    else:
        assert args.mode == 'after'; results.append({'kind':'metadata','case':case,'status':'REJECTED_AS_EXPECTED'})
aliases = [('waves',(1<<32)+16,'waves must'),('y_tile',(1<<32)+2,'y_tile must'),
           ('k_waves',(1<<32)+1,'k_waves must'),('grid_size',(1<<32)+1,'grid_size must'),
           ('staging_code',1<<32,'invalid skinny launch staging code')]
for case in aliases:
    try:
        tests.test_configured_native_rejects_int64_launch_aliases(*case)
    except BaseException as error:
        if args.mode == 'after': raise
        assert 'DID NOT RAISE' in str(error)
        results.append({'kind':'configured','case':case,'unsafe_accept_before':True,
                        'observed':type(error).__name__+': '+str(error)})
    else:
        assert args.mode == 'after'; results.append({'kind':'configured','case':case,'status':'REJECTED_AS_EXPECTED'})
    torch.cuda.synchronize()
props = torch.cuda.get_device_properties(0)
metadata = [{'m':m,'n':n,'k':k,'config':tests._select_native_launch_config(m=m,n=n,k=k,
    launch_budget=props.multi_processor_count,lds_capacity=props.shared_memory_per_block)}
    for m in range(1,9) for n in [512,1024,1536,2048,2176,3072,4096,6144,8192,12288,16384]
    for k in [1024,2048,4096,6144,8192,12288,16384]]
assert len(metadata)==616
(ROOT / (args.mode+'-metadata616.json')).write_text(json.dumps(metadata,indent=2)+'\n')
result={'status':'PASS_'+args.mode.upper(),'native_sha256':native_sha,'results':results,
        'metadata_configs':616,'large_tensors_allocated':False,'kernel_timing':False,
        'unsafe_accept_before':sum(x.get('unsafe_accept_before',False) for x in results),
        'existing_rejection_message_controls':sum(x.get('existing_rejection_message_control',False) for x in results)}
(ROOT / (args.mode+'-regressions.json')).write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
