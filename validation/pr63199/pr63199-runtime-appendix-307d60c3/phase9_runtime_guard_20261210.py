"""Separate gfx1151 runtime mitigation; no changes to the #63199 package."""
import functools
import inspect
import json
import os
from pathlib import Path
import time

ROOT=Path('/tmp/phase9_runtime_guard_full1319_20261210T2310Z')
STATE={}
COUNTERS={}
ORIGINALS={}


def event(kind, **fields):
    record={'time':time.time(),'rank':STATE.get('rank'),'kind':kind,**fields}
    with (ROOT/f"runtime-events-rank{STATE['rank']}.jsonl").open('a') as output:
        output.write(json.dumps(record)+'\n')


def count(name, tensor=None):
    COUNTERS[name]=COUNTERS.get(name,0)+1
    if COUNTERS[name] <= 2:
        event('actual_hook_call',hook=name,count=COUNTERS[name],
              tensor_shape=list(tensor.shape) if tensor is not None else None)


def wrap_base(original, name):
    @functools.wraps(original)
    def guarded(self,*args,**kwargs):
        import torch
        capturing=torch.cuda.is_current_stream_capturing()
        tensor=args[0] if args and isinstance(args[0],torch.Tensor) else None
        if not capturing:
            count('base.'+name+'.entered',tensor)
        try:
            return original(self,*args,**kwargs)
        finally:
            if not capturing:
                torch.accelerator.synchronize()
                count('base.'+name+'.completed',tensor)
    return guarded


class RuntimeMitigationExtension:
    def init_worker_extension(self):
        ROOT.mkdir(parents=True,exist_ok=True)
        STATE.update(rank=int(self.rank),pid=os.getpid(),registered=True,armed=False,
                     start_ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19])
        (ROOT/f"handler-rank{STATE['rank']}.json").write_text(json.dumps(STATE)+'\n')

    def arm_runtime_mitigation(self):
        if STATE['armed']:
            return self.runtime_mitigation_status()
        import torch
        from vllm.device_allocator.alloc_conf import (
            ALLOC_CONF_ENV_VARS,EXPANDABLE_SEGMENTS,current_alloc_conf,
            expandable_segments_enabled,set_alloc_conf,with_conf_flag,
        )
        from vllm.distributed.device_communicators.base_device_communicator import DeviceCommunicatorBase
        from vllm.distributed.parallel_state import get_tp_group
        from vllm.model_executor.layers.logits_processor import LogitsProcessor

        # This RPC runs only after the canonical LLM constructor has completed
        # profile, KV allocation, warmup and all startup graph captures.
        torch.accelerator.synchronize()
        previous=current_alloc_conf()
        updated=with_conf_flag(previous,EXPANDABLE_SEGMENTS,False)
        set_alloc_conf(updated)
        authoritative=next((name for name in ALLOC_CONF_ENV_VARS if os.environ.get(name)),ALLOC_CONF_ENV_VARS[0])
        os.environ[authoritative]=updated
        live=expandable_segments_enabled()
        if live is not False:
            raise RuntimeError(f'Cannot attest live expandable_segments=False: {live!r}')

        # Deliberately wrap historical BASE methods only. CudaCommunicator
        # and PyNccl model-layer overrides remain unmodified.
        methods=('all_reduce','all_gather','reduce_scatter','gather')
        for name in methods:
            original=getattr(DeviceCommunicatorBase,name)
            ORIGINALS['base.'+name]=original
            setattr(DeviceCommunicatorBase,name,wrap_base(original,name))
        original_logits=LogitsProcessor._gather_logits
        ORIGINALS['logits']=original_logits
        @functools.wraps(original_logits)
        def gather_logits(processor,logits):
            if processor.use_all_gather and not torch.cuda.is_current_stream_capturing():
                count('pre_logits.entered',logits)
                torch.cuda.current_stream(logits.device).synchronize()
                count('pre_logits.completed',logits)
            return original_logits(processor,logits)
        LogitsProcessor._gather_logits=gather_logits
        comm=get_tp_group().device_communicator
        STATE.update(armed=True,armed_at=time.time(),startup_alloc_conf=previous,
                     steady_alloc_conf=updated,allocator_env_name=authoritative,
                     live_expandable_segments=live,base_methods=list(methods),
                     pre_logits_sync=True,communicator_class=type(comm).__module__+'.'+type(comm).__qualname__,
                     actual_all_gather_owner=comm.all_gather.__func__.__module__+'.'+comm.all_gather.__func__.__qualname__,
                     all_gather_source_file=inspect.getsourcefile(comm.all_gather),
                     cuda_pynccl_overrides_changed=False)
        (ROOT/f"runtime-arm-rank{STATE['rank']}.json").write_text(json.dumps(STATE,indent=2)+'\n')
        event('runtime_mitigation_armed',state=STATE)
        return self.runtime_mitigation_status()

    def runtime_mitigation_status(self):
        return {**STATE,'counters':dict(COUNTERS)}
