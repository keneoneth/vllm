#!/usr/bin/env python3
"""Read-only E2E attachment builder. Staging is never a final accepted packet."""
import argparse,csv,hashlib,io,json,math,re,statistics
from pathlib import Path

SOURCE='e256e3f01f458c7d56c486e0d69ed247913e511f'
NATIVE='5cff75e55842b70b945f24f82c06573fca38c4949a47e3ec03729a93e10abf8d'
PROVIDER='2c139199102362d672763321c1b034814d6bc69fad7faec262cc215d0cd3f3d4'
PACKAGE='e9ac53da8c9508d3b5446c9b45c705b8cbf844b9fd37eff02efc1c3071f2eef0'
PROTOCOL='c50ebbaff3bc9300adb19ad38ffc3c5726244d913c7d39b1e03843d9349b6282'
PRIVATE=[r'\b(?:\d{1,3}\.){3}\d{1,3}\b',r'/(?:home|mnt|opt|tmp|var/tmp|probe|phase2)/[A-Za-z0-9_.-]+',r'local'+'host/',r'\b(?:frame|halo|mint)[-_]?\d+\b',r'\b(?:[0-9a-f]{2}:){5}[0-9a-f]{2}\b',r'\b[A-Za-z0-9_.-]+@[A-Za-z0-9_.-]+\b',r'ken'+'eoneth',r'codex-ssh'+'-askpass']
LATENCIES=[p+'_'+m+'_ms' for m in ('ttft','tpot','itl','e2el') for p in ('mean','median','std','p50','p90','p95','p99')]
METRICS=['duration','completed','failed','total_input_tokens','total_output_tokens','request_throughput','output_throughput','total_token_throughput',*LATENCIES,'spec_decode_acceptance_rate','spec_decode_acceptance_length','spec_decode_num_drafts','spec_decode_draft_tokens','spec_decode_accepted_tokens','spec_decode_verified_tokens']
SAFE_ENV=['GPU_MEMORY_UTILIZATION','MAX_MODEL_LEN','MAX_NUM_BATCHED_TOKENS','MAX_NUM_SEQS','EXTENSIBLE_KV_CACHE','VLLM_AMDSMI_PREINIT','RAY_MEMORY_MONITOR_REFRESH_MS','WORKER_EXTENSION_CLS','REASONING_PARSER','VLLM_USE_BREAKABLE_CUDAGRAPH','VLLM_USE_V2_MODEL_RUNNER','VLLM_ROCM_USE_AITER','VLLM_DISABLED_KERNELS','HSA_TOOLS_LIB','SPECULATION_MODE']

def digest(b):return hashlib.sha256(b).hexdigest()
def enc(x):return (json.dumps(x,indent=2,allow_nan=False)+'\n').encode()
def readjson(p):return json.loads(Path(p).read_text())
def hashjson(x):return digest(json.dumps(x,sort_keys=True).encode())
def csvbytes(rows,fields):
 s=io.StringIO(newline='');w=csv.DictWriter(s,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows);return s.getvalue().encode()
def expected_ids():
 return [f'S1-dspark-{provider}-{length}-C{c}' for provider in ('baseline','skinny') for c in range(1,9) for length in ('short','long')]+[f'S1-none-skinny-{length}-C{c}' for c in (6,7,8) for length in ('short','long')]
def workload(name):
 c=int(name.rsplit('C',1)[1]);return dict(concurrency=c,input_len=1024 if '-short-' in name else 8192,output_len=1024,provider='baseline' if '-baseline-' in name else 'skinny',speculation='none' if '-none-' in name else 'dspark')
def public_hash_path(s):
 if '/site-packages/' in s:return 'site-packages/'+s.split('/site-packages/',1)[1]
 if '/vllm/' in s:return 'vllm/'+s.split('/vllm/',1)[1]
 if '/DeepSeek-V4-Flash-0731/' in s:return 'DeepSeek-V4-Flash-0731/'+s.split('/DeepSeek-V4-Flash-0731/',1)[1]
 return Path(s).name

def sanitized_text(s,secrets):
 for value,alias in sorted(secrets.items(),key=lambda x:-len(x[0])):
  if len(value)>3:s=s.replace(value,alias)
 s=re.sub(r'\bBearer\s+[^\s\"\']+','Bearer ${OMITTED}',s,flags=re.I)
 s=re.sub(r'\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?','${ADDRESS}',s)
 s=re.sub(r'/(?:home|mnt|opt|tmp|var/tmp|probe)/[^\s\"\'<>),;\]]+','${PRIVATE_PATH}',s)
 return s

def norm_tree(x,secrets):
 if isinstance(x,dict):return {sanitized_text(k,secrets):norm_tree(v,secrets) for k,v in x.items()}
 if isinstance(x,list):return [norm_tree(v,secrets) for v in x]
 return sanitized_text(x,secrets) if isinstance(x,str) else x

def argv_projection(argv,cohort):
 result=[];replace_next=None
 paths={'--base-url':'${API_ORIGIN}','--tokenizer':'DeepSeek-V4-Flash-0731','--result-dir':'${RESULT_DIR}','--model':'${SERVED_MODEL_ALIAS}','--host':'${LISTEN_ADDRESS}','--port':'${API_PORT}','--api-key':'${CREDENTIAL_OMITTED}'}
 for i,arg in enumerate(argv):
  if replace_next is not None:result.append(replace_next);replace_next=None;continue
  if i==0 and arg.startswith('/'):result.append('${EXECUTABLE}');continue
  if i==1 and arg.startswith('/') and Path(arg).name=='vllm':result.append('${VLLM_ENTRYPOINT}');continue
  if i>0 and argv[i-1]=='serve' and arg.startswith('/'):result.append('DeepSeek-V4-Flash-0731');continue
  if arg in paths:result.append(arg);replace_next=paths[arg];continue
  if arg.startswith('runtime_manifest_id='):result.append('runtime_manifest_id='+cohort);continue
  if arg.startswith('/') and arg not in ('/v1/completions',):raise ValueError('Unreviewed absolute command argument; extend explicit projection')
  result.append(arg)
 return result

def numeric_tree(x):
 return x is None or isinstance(x,(int,float,bool)) or isinstance(x,list) and all(numeric_tree(v) for v in x)

def result_projection(raw,cohort,secrets):
 out={};omitted=[]
 safe_strings={'date','endpoint_type','backend','workload_id','request_rate'}
 for k,v in raw.items():
  if numeric_tree(v):out[k]=v
  elif k in safe_strings:out[k]=v
  elif k in ('model_id','tokenizer_id'):out[k]='DeepSeek-V4-Flash-0731'
  elif k=='runtime_manifest_id':out[k]=cohort
  elif k=='protocol_sha256':out[k]=v
  elif k=='generated_texts':out[k]=v  # Exact measured model content; privacy failure never silently rewrites it.
  elif k=='errors':out[k]=[sanitized_text(s,secrets) for s in v]
  elif k=='label' and v is None:out[k]=v
  else:raise ValueError('Unreviewed raw-result field: '+k)
 return out

def runtime_projection(runtime):
 out={k:runtime[k] for k in ('source_revision','source_base_revision','candidate_delta_sha256','package_manifest_sha256','launcher_files_sha256','runtime_guard_probe_sha256') if k in runtime}
 out['pair_alias']='fixed_pair';out['environment']={k:runtime['env'].get(k) for k in SAFE_ENV if k in runtime['env']}
 out['compilation_config']=json.loads(runtime['env']['COMPILATION_CONFIG_JSON'])
 out['roles']={}
 for role in ('head','worker'):
  hashes={public_hash_path(k):v for k,v in runtime[role]['file_sha256'].items()};assert len(hashes)==len(runtime[role]['file_sha256'])
  alias='role_a' if role=='head' else 'role_b'
  out['roles'][alias]={'file_sha256':hashes,'image_content_sha256':runtime[role]['image_id'].removeprefix('sha256:')}
 return out

def control_runtime_check(runtime,selected):
 for key in ('source_revision','source_base_revision','candidate_delta_sha256','package_manifest_sha256','launcher_files_sha256','runtime_guard_probe_sha256'):
  assert runtime.get(key)==selected.get(key),'Fresh control selected-R6 binding differs: '+key
 assert runtime['source_revision']==SOURCE and runtime['package_manifest_sha256']==PACKAGE
 for role in ('head','worker'):
  for key in ('addr','image_id','file_sha256'):
   assert runtime[role][key]==selected[role][key],'Fresh control actual R6 '+role+' '+key+' differs'
 for key in SAFE_ENV+['COMPILATION_CONFIG_JSON','HEAD_NCCL_SOCKET_IFNAME','WORKER_NCCL_SOCKET_IFNAME','WORKER_GLOO_SOCKET_IFNAME']:
  assert runtime['env'].get(key)==selected['env'].get(key),'Fresh control deployment differs: '+key

def control_identity_check(identity,runtime,name,*,require_calls=False):
 for role in ('head','worker'):
  node=identity[role];assert node['hashes']==runtime[role]['file_sha256'] and node['image_id']==runtime[role]['image_id'],'Fresh control actual source/native/image mismatch'
  if require_calls:assert 'runtime_guard' in node,'Post-row control must retain actual observed hooks'
  guard=node.get('runtime_guard') or node['runtime_guard_initial_arm_only'];arm=guard['arm']
  assert arm['armed'] and arm['live_expandable_segments'] is False and arm['pre_logits_sync'] is True and arm['cuda_pynccl_overrides_changed'] is False
  assert str(arm['start_ticks'])==str(guard['current_start_ticks'])
  if require_calls:assert all(guard['observed_hook_minimum_counts'].get(key,0)>0 for key in ('pre_logits.entered','pre_logits.completed','base.all_gather.entered','base.all_gather.completed'))
 process=identity['head']['process'];disabled=(process['environ'].get('VLLM_DISABLED_KERNELS') or '').split(',')
 assert ('RocmGfx1151SkinnyFp8BlockScaledMMKernel' in disabled)==('-baseline-' in name),'Fresh control actual provider disablement mismatch'
 assert process['owns_api_port'] and process['state']!='Z'

def identity_projection(identity,secrets,cohort):
 out={}
 for role,alias in [('head','role_a'),('worker','role_b')]:
  node=identity[role];guard=node.get('runtime_guard') or node.get('runtime_guard_initial_arm_only',{});arm=guard.get('arm',{});process=node.get('process',{})
  hashes={public_hash_path(k):v for k,v in node.get('hashes',{}).items()}
  out[alias]={'hashes':hashes,'image_content_sha256':node.get('image_id','').removeprefix('sha256:'),'API_port_owned':process.get('owns_api_port'),'native_module_mapped':bool(node.get('mapped_native')),'runtime_guard':{k:arm.get(k) for k in ('rank','armed','live_expandable_segments','pre_logits_sync','cuda_pynccl_overrides_changed')},'observed_hook_minimum_counts':guard.get('observed_hook_minimum_counts',{}),'actor_start_identity_matched':str(arm.get('start_ticks'))==str(guard.get('current_start_ticks')) if arm else None}
  out[alias]['runtime_guard_stage']='INITIAL_ARM_ONLY' if 'runtime_guard_initial_arm_only' in node and 'runtime_guard' not in node else ('OBSERVED_POST_ARM_HOOKS' if guard else 'NO_PER_ROW_GUARD_PROBE')
  if process:
   out[alias]['actual_server_argv']=argv_projection(process['argv'],cohort)
   out[alias]['actual_environment']={k:process.get('environ',{}).get(k) for k in SAFE_ENV if k in process.get('environ',{})}
 return out

def quantile(v,p):
 v=sorted(v);i=(len(v)-1)*p/100;lo=int(i);hi=math.ceil(i);return v[lo]+(v[hi]-v[lo])*(i-lo)
def close(a,b):assert math.isclose(a,b,rel_tol=2e-9,abs_tol=2e-7),(a,b)
def check_result(raw,name):
 w=workload(name);c=w['concurrency'];assert raw['workload_id']==name and raw['num_prompts']==c and raw['max_concurrency']==c and raw['protocol_sha256']==PROTOCOL
 assert raw['completed']==c and raw['failed']==0 and raw['input_lens']==[w['input_len']]*c and raw['output_lens']==[1024]*c
 assert raw['total_input_tokens']==c*w['input_len'] and raw['total_output_tokens']==c*1024
 for key in ['ttfts','latencies','itls','start_times','queue_times','generated_texts','errors']:assert len(raw[key])==c
 assert not any(raw['errors']);close(raw['output_throughput'],raw['total_output_tokens']/raw['duration']);close(raw['request_throughput'],c/raw['duration'])
 data={'ttft':raw['ttfts'],'e2el':raw['latencies'],'tpot':[(e-t)/(n-1) for e,t,n in zip(raw['latencies'],raw['ttfts'],raw['output_lens']) if n>1],'itl':[x for v in raw['itls'] for x in v]}
 for name,v in data.items():
  if not v:continue
  close(raw['mean_'+name+'_ms'],statistics.mean(v)*1000)
  for p in (50,90,95,99):close(raw[f'p{p}_{name}_ms'],quantile(v,p)*1000)

def scan(files):
 for n,b in files.items():
  for pat in PRIVATE:assert not re.search(pat,b.decode(),re.I),(n,pat)

def flagged_comparisons(comparisons):
 return [c for c in comparisons if c.get('observed_regression_metrics') or c.get('status')=='RECHECK_OBSERVED_REGRESSION']


def regression_review(comparisons,attempts,dispositions=None,*,final=False,secrets=None):
 """Keep actual primary flags plus every corresponding attempt; never clear a loss."""
 flagged=flagged_comparisons(comparisons);by_id={a['attempt_id']:a for a in attempts};actual={}
 for d in dispositions or []:
  assert isinstance(d,dict),'Each actual disposition must be an object'
  case=d.get('case_id');assert isinstance(case,str) and case in {c['workload_id'] for c in flagged},'Disposition does not match a report-flagged case: '+str(case)
  assert case not in actual,'Duplicate case disposition: '+case
  for key in ('status','disposition','reason'):assert isinstance(d.get(key),str) and d[key].strip(),'Actual disposition lacks '+key+': '+case
  assert not re.search(r'pending|awaiting|unresolved|unreviewed|^open$|todo',d['status'],re.I),'Case disposition remains pending: '+case
  assert type(d.get('threshold_pct')) in (int,float) and d['threshold_pct']==1.0,'Disposition threshold differs from existing1-percent regression policy: '+case
  resolved=[]
  assert isinstance(d.get('attempt_refs'),list),'Disposition attempt_refs must be an array'
  for ref in d['attempt_refs']:
   assert isinstance(ref,dict),'Each actual attempt reference must be an object'
   if 'attempt_id' in ref:
    assert set(ref)=={'attempt_id'},'Alias reference has unreviewed fields'
    assert ref['attempt_id'] in by_id,'Disposition references an unknown public attempt alias'
    target=by_id[ref['attempt_id']]
    assert target['source_hashes'],'Disposition alias has no actual artifact evidence'
   else:
    assert set(ref)=={'workload_id','source_file','source_sha256'},'Use a public alias or workload/file/hash reference'
    assert ref['source_file'] in ('result.json','command.json','validation.json','bench.log'),'Unsupported disposition evidence file'
    assert isinstance(ref['source_sha256'],str) and re.fullmatch(r'[a-f0-9]{64}',ref['source_sha256']),'Invalid disposition evidence SHA'
    matches=[a for a in attempts if a['workload_id']==ref['workload_id'] and a['source_hashes'].get(ref['source_file'])==ref['source_sha256']]
    assert len(matches)==1,'Disposition hash does not identify one actual retained attempt'
    target=matches[0]
   resolved.append(target['attempt_id'])
  assert resolved and len(resolved)==len(set(resolved)),'Disposition must reference distinct actual attempts: '+case
  actual[case]={k:(sanitized_text(d[k],secrets or {}) if k in ('status','disposition','reason') else d[k]) for k in ('case_id','status','disposition','reason','threshold_pct')}
  actual[case]['attempt_refs']=[{'attempt_id':a,'workload_id':by_id[a]['workload_id'],'kind':by_id[a]['kind'],'primary':by_id[a]['primary'],'source_hashes':by_id[a]['source_hashes'],'public_files':by_id[a]['files']} for a in resolved]
 cases=[]
 for c in flagged:
  case=c['workload_id'];names={c['baseline_id'],c['candidate_id']}
  related=[a for a in attempts if a['workload_id'] in names]
  disposition=actual.get(case)
  if disposition:
   assert {a['attempt_id'] for a in related}.issubset({r['attempt_id'] for r in disposition['attempt_refs']}),'Disposition omits a corresponding original/repeat/orphan attempt: '+case
  elif final:raise AssertionError('Actual root regression disposition is missing: '+case)
  cases.append({'case_id':case,'primary_status':c['status'],'observed_regression_metrics':c.get('observed_regression_metrics',[]),'primary_changes':c.get('changes',{}),'threshold_pct':1.0,'all_corresponding_attempts':[{'attempt_id':a['attempt_id'],'workload_id':a['workload_id'],'kind':a['kind'],'primary':a['primary'],'eligible':a['eligible'],'source_hashes':a['source_hashes'],'public_files':a['files']} for a in related],'root_disposition':disposition,'review_status':'ACTUAL_ROOT_DISPOSITION_RETAINED' if disposition else 'PENDING_ACTUAL_ROOT_DISPOSITION','primary_metrics_replaced':False})
 return {'flagged_case_ids':[c['workload_id'] for c in flagged],'pending_case_ids':[c['case_id'] for c in cases if c['root_disposition'] is None],'all_flagged_cases_have_actual_disposition':all(c['root_disposition'] is not None for c in cases),'primary_metrics_unchanged':True,'cases':cases}


def build(args):
 assert not args.output.exists(),'Output must be a fresh directory'
 if args.mode=='staging':assert not args.acceptance and not args.acceptance_sha256,'Staging does not consume an acceptance artifact'
 source_index=readjson(args.inputs);paths={k:Path(v).resolve() for k,v in source_index.items()};cache={};identities={}
 def data(path,alias):
  path=Path(path).resolve()
  if path not in cache:cache[path]=path.read_bytes()
  identities[alias]={'bytes':len(cache[path]),'sha256':digest(cache[path])};return cache[path]
 def obj(path,alias):return json.loads(data(path,alias))
 report=obj(paths['report'],'authoritative_report');reader_bytes=data(paths['reader'],'authoritative_reader')
 assert report['required_rows']==38 and report['retained_baseline_rows']==16 and report['required_new_skinny_rows']==22 and report['source_revision']==SOURCE
 baseline=obj(paths['baseline_cohort']/'qualified-runtime.json','retained_runtime');selected=obj(paths['selected_cohort']/'qualified-runtime.json','selected_runtime')
 pair=tuple(baseline[role]['addr'] for role in ('head','worker'));assert tuple(report['physical_pair'])==pair==tuple(selected[role]['addr'] for role in ('head','worker'))
 audit=obj(paths['baseline_compatibility'],'baseline16_compatibility');compat=obj(paths['r6_compatibility'],'selected_baseline_compatibility');gpu=obj(paths['gpu_identity'],'GPU_identity');network=obj(paths['network'],'selected_negotiated_network')
 assert digest(cache[paths['r6_compatibility']])==report['baseline_compatibility_audit_sha256'] and compat['previous16row_audit_sha256']==digest(cache[paths['baseline_compatibility']])
 assert compat['selected_source_revision']==SOURCE and compat['selected_native_sha256']==NATIVE and compat['selected_package_manifest_sha256']==PACKAGE and compat['provider_sha256']==PROVIDER and compat['retained_A16_default_attempts_unchanged'] and compat['disabled_provider_skipped_before_support_constructor_preparation'] and compat['all_embedded_GPU_bytes_identical']
 assert gpu['new_native_sha256']==NATIVE and gpu['old_GPU_sections']==gpu['new_GPU_sections']
 assert selected['source_revision']==SOURCE and selected['package_manifest_sha256']==PACKAGE
 for role in ('head','worker'):
  hashes=selected[role]['file_sha256']
  for suffix,expected_hash in [('vllm/_rocm_C.abi3.so',NATIVE),('vllm/model_executor/kernels/linear/fp8/rocm_gfx1151.py',PROVIDER),('phase9_runtime_guard_20261210.py','93bfc4910330fd241115306a08207d0c8dad8d4cba1fe75a1cf04062b936dd59'),('gfx1151_steady_state_api.py','3ae2ac01234c863cadb11c0d4851e8dcc482052eeddb12c28629b87e3bd44c80')]:assert [h for path,h in hashes.items() if path.endswith('/'+suffix)]==[expected_hash]
 secrets={}
 for runtime in (baseline,selected):
  for role in ('head','worker'):
   for field in ('addr','container'):secrets[str(runtime[role][field])]='${'+role.upper()+'_'+field.upper()+'}'
  if runtime.get('surface_id'):secrets[runtime['surface_id']]='${RUNTIME_ALIAS}'
  if runtime['env'].get('IMAGE'):secrets[runtime['env']['IMAGE']]='${IMAGE_ALIAS}'
 for role in ('head','worker'):
  old=next(x for x in audit['network'] if x['role']==role);new=network[role]
  assert int(new['sysfs']['speed'])==old['saved_speed_mbps']==1000 and int(new['sysfs']['mtu'])==old['saved_mtu']==1500
  assert new['interface']==old['nic'] and new['effective_container_environment']['NCCL_IB_DISABLE']==audit['configured_transport']['NCCL_IB_DISABLE']=='1'
  secrets[new['interface']]='${SOCKET_INTERFACE_'+role.upper()+'}';secrets[new['sysfs']['address']]='${LINK_ADDRESS_'+role.upper()+'}'
 expected=set(expected_ids());referenced={};records=[]
 for a in report['attempts']+report.get('control_attempts',[]):
  name=a['workload_id'];assert name in expected
  path=Path(a['artifact']).resolve();assert path not in referenced,'Duplicate authoritative attempt artifact'
  referenced[path]=a;records.append((path,a))
 # Keep unreferenced retries/failures/in-flight artifacts separate; never promote them.
 cohorts=[('baseline_cohort',('A',)),('selected_cohort',('B','D'))]
 control_dir=Path(report.get('control_cohort',{}).get('directory','')).resolve() if report.get('control_cohort') else None
 if control_dir:
  paths['control_cohort']=control_dir;cohorts.append(('control_cohort',('A','B')))
  for filename in ('qualified-runtime.json','row-status.json'):
   if (control_dir/filename).exists():data(control_dir/filename,'control_'+filename)
 for cohort,groups in cohorts:
  for group in groups:
   parent=paths[cohort]/'runs'/group
   if not parent.exists():continue
   candidates={f.parent.resolve() for filename in ('command.json','validation.json','result.json') for f in parent.rglob(filename)}
   for path in sorted(candidates):
    if path in referenced:continue
    name=path.name
    if name not in expected:continue
    if cohort=='control_cohort' and name not in ('S1-dspark-baseline-long-C3','S1-dspark-skinny-long-C3'):raise ValueError('Unexpected control workload')
    a={'workload_id':name,'kind':'control_orphan' if cohort=='control_cohort' else 'orphan_unreferenced','control_cohort':cohort=='control_cohort','eligible':False,'rejection_reasons':['Not a primary/repeat in authoritative final reader; retained without promotion'],'record':{}}
    referenced[path]=a;records.append((path,a))
 files={};put=lambda n,b:files.__setitem__(n,b);attempts=[];gaps=[]
 for index,(path,a) in enumerate(records):
  alias=f'attempt_{index+1:03d}';name=a['workload_id'];is_control=a.get('control_cohort') is True or a['kind'].startswith('control_');cohort='fresh_matched_R6_longC3_control' if is_control else ('retained_baseline' if '-baseline-' in name else 'selected_candidate_attempts');item={'attempt_id':alias,'workload_id':name,'kind':a['kind'],'eligible':a['eligible'],'primary':a['kind']=='original' and not is_control,'cohort':cohort,'control_cohort':is_control,'counts_toward_primary38':a['kind']=='original' and not is_control,'record_status':a.get('record',{}).get('status'),'rejection_reasons':norm_tree(a.get('rejection_reasons',[]),secrets),'workload':workload(name),'files':{},'source_hashes':{}}
  if is_control:assert name in ('S1-dspark-baseline-long-C3','S1-dspark-skinny-long-C3') and a['kind'].startswith('control_')
  actual_runtime=None;artifact_runtime=path.parent/'runtime.json'
  if artifact_runtime.is_file():actual_runtime=obj(artifact_runtime,alias+'_actual_runtime')
  if is_control:
   assert actual_runtime is not None,'Fresh control must retain its own actual runtime; old baseline fallback prohibited'
   control_runtime_check(actual_runtime,selected)
   for role in ('head','worker'):secrets[actual_runtime[role]['container']]='${CONTROL_'+role.upper()+'_CONTAINER}'
   secrets[actual_runtime['surface_id']]='${CONTROL_RUNTIME_ALIAS}'
  for filename in ['result.json','command.json','validation.json','request-accounting.json','identity-before.json','identity-after.json']:
   f=path/filename
   if not f.exists():
    if filename in ('result.json','command.json','validation.json'):gaps.append({'attempt_id':alias,'missing':filename})
    continue
   raw=obj(f,alias+'_'+filename);item['source_hashes'][filename]=digest(cache[f.resolve()]);destination='attempts/'+alias+'/'+filename
   if filename=='result.json':
    public=result_projection(raw,cohort,secrets);item['metrics']={k:raw.get(k) for k in METRICS};item['counts']={k:raw.get(k) for k in ('completed','failed','total_input_tokens','total_output_tokens')}
    if a['eligible']:
     check_result(raw,name)
     for metric,value in a.get('metrics',{}).items():assert raw.get(metric)==value,'Authoritative report/raw metric differs: '+metric
     if a['kind']=='original' and '-baseline-' in name and not is_control:
      saved=next(row for row in audit['baseline_rows'] if row['id']==name);assert digest(cache[f.resolve()])==saved['raw_sha256'],'Retained original baseline raw changed'
   elif filename=='command.json':
    assert raw['protocol_sha256']==PROTOCOL and hashjson(raw['protocol'])==PROTOCOL
    public={'argv':argv_projection(raw['argv'],cohort),'protocol':raw['protocol'],'protocol_sha256':raw['protocol_sha256'],'runtime_sha256':raw['runtime_sha256'],'workload':{k:raw['workload'][k] for k in ('provider','speculation','concurrency','workload','input_len','output_len','id','group')},'retry_reason':sanitized_text(raw.get('retry_reason') or '',secrets),'repeat_reason':sanitized_text(raw.get('repeat_reason') or '',secrets),'credentials_omitted':True}
   elif filename=='validation.json':
    public={k:raw[k] for k in ('workload_id','group','status','source_revision','runtime_sha256','protocol_sha256','error_count','timeout_count','metrics') if k in raw};public['reasons']=norm_tree(raw.get('reasons',[]),secrets);public['native_sha256']={('role_a' if role=='head' else 'role_b'):{public_hash_path(k):v for k,v in hashes.items()} for role,hashes in raw.get('native_sha256',{}).items()}
   elif filename.startswith('identity-'):
    if is_control and a['eligible']:control_identity_check(raw,actual_runtime,name,require_calls=filename=='identity-after.json')
    public=identity_projection(raw,secrets,cohort)
   else:public=norm_tree(raw,secrets)
   put(destination,enc(public));item['files'][filename]=destination
  if a['eligible']:assert {'result.json','command.json','validation.json','identity-before.json','identity-after.json'}.issubset(item['files']),'Eligible attempt lacks required raw files'
  if actual_runtime is not None:
   destination='attempts/'+alias+'/runtime.public.json';put(destination,enc(runtime_projection(actual_runtime)));item['files']['runtime.json']=destination
  if is_control and a.get('selector_proof'):
   evidence=a['selector_proof'];selector=obj(evidence['proof_file'],alias+'_selector_state');initial=obj(evidence['identity_file'],alias+'_selector_initial_identity');log=data(evidence['log_file'],alias+'_selector_log')
   for filename,path in [('selector-state.json',evidence['proof_file']),('identity-initial-arm-only.json',evidence['identity_file']),('actual-selector-backend.log',evidence['log_file'])]:
    assert digest(cache[Path(path).resolve()])==evidence['source_hashes'][filename]
    item['source_hashes'][filename]=evidence['source_hashes'][filename]
   expected_backend='AiterFp8BlockLinearKernel' if '-baseline-' in name else 'RocmGfx1151SkinnyFp8BlockScaledMMKernel'
   arm=initial['head']['runtime_guard_initial_arm_only']['arm']
   assert selector['status']=='PASS_ACTUAL_STARTUP_BACKEND_TABLE' and selector['selected_backend']==expected_backend
   assert selector['actual_rank0_arm_pid']==arm['pid'] and selector['actual_rank0_armed_at']==arm['armed_at'] and str(selector['rank0_start_ticks'])==str(arm['start_ticks'])
   assert selector['collected_log_sha256']==digest(log) and [(x['count'],x['backend']) for x in selector['entries']]==[(279,expected_backend),(19,expected_backend)]
   assert selector['worker_proc_environ_authoritative'] is False and selector['new_worker_callbacks_or_observers'] is False
   initial_env=initial['head']['process']['environ'];disabled=(initial_env.get('VLLM_DISABLED_KERNELS') or '').split(',')
   assert ('RocmGfx1151SkinnyFp8BlockScaledMMKernel' in disabled)==('-baseline-' in name)
   entries=[{'count':entry['count'],'backend':entry['backend'],'line':re.sub(r'pid=\d+','pid=${ACTOR}',sanitized_text(entry['line'],secrets))} for entry in selector['entries']]
   projected={'status':selector['status'],'group':selector['group'],'selected_backend':expected_backend,'target_count':279,'draft_count':19,'entries':entries,'startup_began_unix':selector['startup_began_unix'],'actual_rank0_armed_at':selector['actual_rank0_armed_at'],'actual_arm_PID_start_time_and_log_window_verified_locally':evidence['actual_arm_PID_start_time_and_log_window_verified'],'both_rank_initial_arms_and_source_verified_locally':True,'initial_API_environment':{k:initial_env.get(k) for k in SAFE_ENV if k in initial_env},'worker_proc_environ_authoritative':False,'new_worker_callbacks_or_observers':False,'source_hashes':evidence['source_hashes'],'scope':'Actual rank0 startup target/draft class selection, not GPU invocation counts; canonical API disablement and both-rank source/arms/row hooks remain separately required.'}
   destination='attempts/'+alias+'/selector-state.public.json';put(destination,enc(projected));item['files']['selector-state.json']=destination
  if is_control and a['eligible']:assert 'selector-state.json' in item['files'],'Eligible fresh control lacks actual backend-table selection proof'
  if a['eligible'] and ('-skinny-' in name or is_control):
   assert 'request-accounting.json' in item['files'];account=json.loads(files[item['files']['request-accounting.json']]);assert account['status']=='PASS' and account['expected_total_delta']==account['observed_total_delta']==workload(name)['concurrency']+1
  if not a['eligible'] and (path/'bench.log').exists():
   log=data(path/'bench.log',alias+'_bench.log').decode(errors='replace');item['source_hashes']['bench.log']=digest(cache[(path/'bench.log').resolve()]);destination='attempts/'+alias+'/bench.sanitized.log';put(destination,sanitized_text(log,secrets).encode());item['files']['bench.log']=destination
  attempts.append(item)
 primary={a['workload_id']:a for a in attempts if a['primary']};valid={name for name,a in primary.items() if a['eligible']};assert len(valid)==report['valid_rows'] and set(report['missing_or_rejected_ids'])==expected-valid
 assert sum('-skinny-' in name for name in valid)==report['valid_new_skinny_rows']
 final_complete=report['complete'] is True and len(valid)==38 and not report['missing_or_rejected_ids']
 review=regression_review(report['comparisons'],attempts)
 acceptance=None
 if args.mode=='final':
  assert final_complete,'Final packet refused: authoritative38 valid rows are incomplete'
  assert args.acceptance and args.acceptance_sha256,'Final packet requires an actual acceptance file AND its expected SHA256'
  acceptance_raw=obj(args.acceptance,'actual_root_performance_acceptance');assert digest(cache[args.acceptance.resolve()])==args.acceptance_sha256,'Actual acceptance hash differs'
  bindings={'performance_accepted':True,'final_results_sha256':digest(cache[paths['report']]),'final_reader_sha256':digest(reader_bytes),'baseline_compatibility_audit_sha256':digest(cache[paths['r6_compatibility']]),'source_revision':SOURCE,'native_sha256':NATIVE,'provider_sha256':PROVIDER,'package_manifest_sha256':PACKAGE,'pair_equivalence_verified':True,'transport_equivalence_verified':True}
  for k,v in bindings.items():assert acceptance_raw.get(k)==v,'Acceptance binding differs: '+k
  assert isinstance(acceptance_raw.get('regression_dispositions'),list),'Actual acceptance must preserve per-case regression dispositions (empty list only when no cases are flagged)'
  review=regression_review(report['comparisons'],attempts,acceptance_raw['regression_dispositions'],final=True,secrets=secrets)
  acceptance={k:acceptance_raw[k] for k in bindings};acceptance['source_file_sha256']=args.acceptance_sha256
  acceptance['regression_dispositions']=[c['root_disposition'] for c in review['cases']]
  put('performance-acceptance.public.json',enc(acceptance))
 put('regression-review.public.json',enc(review))
 comparisons=[]
 for c in report['comparisons']:
  x={k:v for k,v in c.items() if k not in ('baseline','candidate')}
  for side in ('baseline','candidate'):
   if side in c:x[side+'_attempt_id']=primary[c[side]['workload_id']]['attempt_id']
  comparisons.append(x)
 control_primary={a['workload_id']:a for a in attempts if a['kind']=='control_original'}
 control_comparisons=[]
 for c in report.get('control_comparisons',[]):
  x={k:v for k,v in c.items() if k not in ('baseline','candidate')}
  for side in ('baseline','candidate'):
   if side in c:x[side+'_attempt_id']=control_primary[c[side]['workload_id']]['attempt_id']
  control_comparisons.append(x)
 control_cohort={k:v for k,v in report.get('control_cohort',{}).items() if k in ('kind','status','primary','counts_toward_primary38','source_revision','package_manifest_sha256','runtime_sha256')}
 control_cohort['rejection_reasons']=norm_tree(report.get('control_cohort',{}).get('rejection_reasons',[]),secrets)
 controls=[a for a in attempts if a['control_cohort']]
 for a in controls:assert not a['primary'] and not a['counts_toward_primary38']
 setup_failures=[]
 for index,failure in enumerate(report.get('control_setup_failures',[])):
  assert failure['kind']=='controller_setup_failure_before_benchmark' and failure['benchmark_requests']==0 and failure['model_or_performance_failure'] is False and failure['measured_row'] is False
  alias=f'setup_failure_{index+1:03d}';sources=[]
  for offset,source in enumerate(failure['files']):
   value=data(source['path'],alias+f'_artifact_{offset+1:03d}');assert digest(value)==source['sha256'] and len(value)==source['bytes']
   sources.append({'source_alias':alias+f'_artifact_{offset+1:03d}','sha256':source['sha256'],'bytes':source['bytes']})
  raw=obj(failure['failure_file'],alias+'_failure');setup_failures.append({'setup_failure_id':alias,'kind':failure['kind'],'group':failure['group'],'reason':sanitized_text(failure['reason'],secrets),'benchmark_requests':0,'model_or_performance_failure':False,'measured_row':False,'error':sanitized_text(raw['error'],secrets),'traceback':sanitized_text(raw['traceback'],secrets),'source_artifacts':sources,'failure_source_sha256':digest(cache[Path(failure['failure_file']).resolve()]),'worker_proc_environ_authoritative':False})
 control_packet={'cohort':control_cohort,'attempts':controls,'comparisons':control_comparisons,'setup_failures':setup_failures,'primary38_unchanged':True,'no_promotion_or_averaging':True}
 put('matched-C3-controls.public.json',enc(control_packet))
 for case in review['cases']:
  if case['case_id']=='S1-dspark-long-C3':case['related_control_setup_failure_ids']=[failure['setup_failure_id'] for failure in setup_failures]
 put('regression-review.public.json',enc(review))
 public_report={k:report[k] for k in ('generated_utc','required_rows','retained_baseline_rows','required_new_skinny_rows','valid_rows','valid_new_skinny_rows','missing_or_rejected_ids','complete','source_revision','baseline_compatibility_audit_sha256','rules')};public_report.update(pair_alias='fixed_pair',reader_reported_performance_accepted=report['performance_accepted'],performance_accepted=acceptance is not None,comparisons=comparisons,attempts=attempts,errors=norm_tree(report.get('errors',[]),secrets),gaps=gaps,regression_review_file='regression-review.public.json',control_cohort=control_cohort,control_comparisons=control_comparisons,matched_controls_file='matched-C3-controls.public.json')
 put('final-results.public.json',enc(public_report))
 put('provenance/retained-runtime.public.json',enc(runtime_projection(baseline)));put('provenance/selected-runtime.public.json',enc(runtime_projection(selected)))
 transport={'pair_alias':'fixed_pair','same_private_physical_pair_verified_locally':True,'no_hardware_speed_normalization':True,'roles':{('role_a' if role=='head' else 'role_b'):{'negotiated_speed_mbps':int(network[role]['sysfs']['speed']),'MTU':int(network[role]['sysfs']['mtu']),'interface_matches_retained_evidence_verified_locally':True,'configured_IB_disabled':network[role]['effective_container_environment']['NCCL_IB_DISABLE']=='1'} for role in ('head','worker')},'basis':'Saved negotiated Ethernet and matching configured socket/disabled-IB interface evidence','observed_RCCL_NET_transport_proof_retained':False,'negotiated_speed_is_not_application_or_Internet_bandwidth':True};put('provenance/transport-equivalence.public.json',enc(transport))
 compatible={k:compat[k] for k in ('status','selected_source_revision','selected_package_manifest_sha256','selected_native_sha256','provider_sha256','retained_A16_default_attempts_unchanged','repeat_A16_required','previous16row_audit_sha256','package_delta_from_original_baseline','package_delta_from_R5','disabled_provider_skipped_before_support_constructor_preparation','original_fallback_quantizer_preparation_runtime_core_helpers_unchanged','new_native_host_changes','all_embedded_GPU_bytes_identical','old_kernel_catalogue_reused_without_perf_repeat','all616_metadata_configs_unchanged','no_baseline_or_model_queries_in_this_addendum','new_actual_final_E2E_rows_required')};compatible.update(retained_per_row_hook_probe_present=audit['per_row_hook_count_probe_present'],old_actual_API_and_rank_identity_stable_all16_verified_locally=True,safe_limitations=['Old baseline has group-level hooks and matching per-row API/rank identity; no missing per-row hook counters are invented.','Transport equivalence uses saved negotiated/configured Ethernet; no old observed RCCL NET trace is invented.']);put('provenance/baseline-compatibility.public.json',enc(compatible));put('provenance/gpu-section-comparison.json',enc(gpu))
 table=[]
 for name in expected_ids():
  a=primary.get(name);table.append({'workload_id':name,'attempt_id':a['attempt_id'] if a else None,'status':'VALID' if a and a['eligible'] else 'MISSING_OR_REJECTED',**{k:a.get('metrics',{}).get(k) if a else None for k in METRICS}})
 put('primary38.csv',csvbytes(table,['workload_id','attempt_id','status',*METRICS]))
 allrows=[{'attempt_id':a['attempt_id'],'workload_id':a['workload_id'],'kind':a['kind'],'primary':a['primary'],'eligible':a['eligible'],**a.get('metrics',{})} for a in attempts];put('all-attempt-metrics.csv',csvbytes(allrows,['attempt_id','workload_id','kind','primary','eligible',*METRICS]))
 put('control-attempt-metrics.csv',csvbytes([{'attempt_id':a['attempt_id'],'workload_id':a['workload_id'],'kind':a['kind'],'primary':a['primary'],'eligible':a['eligible'],**a.get('metrics',{})} for a in controls],['attempt_id','workload_id','kind','primary','eligible',*METRICS]))
 put('original-comparisons.json',enc([c for c in comparisons if c['kind']=='original_vs_skinny_dspark_on']));put('speculation-ablation-comparisons.json',enc([c for c in comparisons if c['kind']=='skinny_dspark_on_vs_off']))
 status={'status':'FINAL_ACCEPTED_PUBLIC_PACKET' if acceptance else 'INCOMPLETE_LOCAL_STAGING_NOT_ACCEPTED','mode':args.mode,'complete38':final_complete,'performance_accepted':acceptance is not None,'primary_valid_rows':len(valid),'selected_valid_rows':report['valid_new_skinny_rows'],'attempts_retained':len(attempts),'control_cohort_status':control_cohort.get('status','NOT_REPORTED'),'control_attempts_retained':len(controls),'control_setup_failures_retained':len(setup_failures),'pending_regression_disposition_case_ids':review['pending_case_ids'],'missing_or_rejected_ids':sorted(expected-valid),'raw_gaps':gaps,'no_fastest_promotion_or_repeat_averaging':True,'no_host_API_GPU_network_actions':True};put('STATUS.json',enc(status))
 provenance={'schema':'pr63199-final-e2e-public-source-v1','inputs_by_public_alias':identities,'transformation_rules':['One physical pair becomes fixed_pair; roles become role_a/role_b. Private image/container/process/NIC/address/origin identifiers omitted, hashes retained.','All numeric scalar/array raw result values are copied unchanged; measured generated_texts are copied unchanged and fail privacy checking rather than being silently modified.','Raw model/tokenizer/runtime aliases normalized; errors/reasons/failed bench logs redact infrastructure and bearer text only.','Actual benchmark/server argv have explicit executable/tokenizer/model/address/output/API-key normalization; workload/protocol/timing arguments retained.','All primary/repeat/pending/orphan attempts are separate. Orphans never become primary. In-flight/missing files remain visible gaps.','Actual acceptance is a separate input; reader performance_accepted=false is preserved as reader_reported_performance_accepted.','Actual per-case regression status/disposition/reason/threshold are whitelisted and infrastructure-normalized; source-file hashes/public aliases resolve to all original/repeat/pending/orphan attempts, with primary metrics unchanged.'],'authoritative_reader_sha256':digest(reader_bytes),'authoritative_report_sha256':digest(cache[paths['report']]),'raw_numeric_values_unchanged':True,'selected_source_revision':SOURCE,'legacy_workload_S1_is_label_only':True};put('source-provenance.json',enc(provenance))
 put('README.md',Path(__file__).with_name('PACKET_README.template.md').read_bytes());put('build_e2e.py',Path(__file__).read_bytes());put('PACKET_README.template.md',Path(__file__).with_name('PACKET_README.template.md').read_bytes())
 scan(files)
 for f,b in cache.items():assert f.read_bytes()==b,'A live source changed during snapshot; use a fresh snapshot after row boundary'
 manifest={'schema':'pr63199-final-e2e-public-manifest-v1','status':status['status'],'mode':args.mode,'acceptance_source_sha256':args.acceptance_sha256 if acceptance else None,'outputs':{n:{'bytes':len(b),'sha256':digest(b)} for n,b in sorted(files.items())}};put('manifest.json',enc(manifest));put('SHA256SUMS',''.join(digest(b)+'  '+n+'\n' for n,b in sorted(files.items())).encode())
 args.output.mkdir(parents=True)
 for n,b in files.items():f=args.output/n;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(b)
 verify(args.output)

def verify(root):
 manifest=readjson(root/'manifest.json');files={str(f.relative_to(root)):f.read_bytes() for f in root.rglob('*') if f.is_file()};assert set(files)==set(manifest['outputs'])|{'manifest.json','SHA256SUMS'}
 for n,s in manifest['outputs'].items():assert digest(files[n])==s['sha256'] and len(files[n])==s['bytes']
 checks={line.split('  ',1)[1]:line.split('  ',1)[0] for line in files['SHA256SUMS'].decode().splitlines()};assert set(checks)==set(files)-{'SHA256SUMS'}
 for n,h in checks.items():assert digest(files[n])==h
 scan(files);report=json.loads(files['final-results.public.json']);status=json.loads(files['STATUS.json']);primary={a['workload_id']:a for a in report['attempts'] if a['primary']};valid={n for n,a in primary.items() if a['eligible']}
 assert len(valid)==report['valid_rows']==status['primary_valid_rows'] and set(expected_ids())-valid==set(report['missing_or_rejected_ids'])
 assert len(report['comparisons'])==22 and report['required_rows']==38
 primary_csv=list(csv.DictReader(io.StringIO(files['primary38.csv'].decode())));assert len(primary_csv)==38 and {r['workload_id'] for r in primary_csv}==set(expected_ids())
 for row in primary_csv:
  a=primary.get(row['workload_id']);assert row['status']==('VALID' if a and a['eligible'] else 'MISSING_OR_REJECTED')
  for metric in METRICS:assert row[metric]==('' if a is None or a.get('metrics',{}).get(metric) is None else str(a['metrics'][metric]))
 all_csv=list(csv.DictReader(io.StringIO(files['all-attempt-metrics.csv'].decode())));assert len(all_csv)==len(report['attempts'])
 for row,a in zip(all_csv,report['attempts']):
  assert row['attempt_id']==a['attempt_id'] and row['kind']==a['kind'] and row['eligible']==str(a['eligible']) and row['primary']==str(a['primary'])
  for metric in METRICS:assert row[metric]==('' if a.get('metrics',{}).get(metric) is None else str(a['metrics'][metric]))

 for a in report['attempts']:
  if 'result.json' in a['files']:
   raw=json.loads(files[a['files']['result.json']])
   for k,v in a.get('metrics',{}).items():assert raw.get(k)==v,(a['attempt_id'],k)
   if a['eligible']:check_result(raw,a['workload_id'])
  if a['kind'] in ('orphan_unreferenced','control_orphan'):assert not a['primary'] and not a['eligible']
  if 'command.json' in a['files']:
   c=json.loads(files[a['files']['command.json']]);assert c['protocol_sha256']==hashjson(c['protocol'])==PROTOCOL
  if a.get('control_cohort'):
   assert a['kind'].startswith('control_') and not a['primary'] and a['counts_toward_primary38'] is False and a['cohort']=='fresh_matched_R6_longC3_control'
   assert a['workload_id'] in ('S1-dspark-baseline-long-C3','S1-dspark-skinny-long-C3')
   runtime=json.loads(files[a['files']['runtime.json']]);selected=json.loads(files['provenance/selected-runtime.public.json'])
   assert runtime['source_revision']==SOURCE and runtime['package_manifest_sha256']==PACKAGE
   assert all(runtime[k]==selected[k] for k in ('source_base_revision','candidate_delta_sha256','launcher_files_sha256','runtime_guard_probe_sha256'))
   assert runtime['roles']==selected['roles']
   if a['eligible']:
    selector=json.loads(files[a['files']['selector-state.json']]);backend='AiterFp8BlockLinearKernel' if '-baseline-' in a['workload_id'] else 'RocmGfx1151SkinnyFp8BlockScaledMMKernel'
    assert selector['status']=='PASS_ACTUAL_STARTUP_BACKEND_TABLE' and selector['selected_backend']==backend and selector['target_count']==279 and selector['draft_count']==19
    assert [(entry['count'],entry['backend']) for entry in selector['entries']]==[(279,backend),(19,backend)]
    assert selector['actual_arm_PID_start_time_and_log_window_verified_locally'] and selector['both_rank_initial_arms_and_source_verified_locally']
    assert selector['worker_proc_environ_authoritative'] is False and selector['new_worker_callbacks_or_observers'] is False
    assert all(a['source_hashes'][name]==sha for name,sha in selector['source_hashes'].items())
    disabled=(selector['initial_API_environment'].get('VLLM_DISABLED_KERNELS') or '').split(',')
    assert ('RocmGfx1151SkinnyFp8BlockScaledMMKernel' in disabled)==('-baseline-' in a['workload_id'])
    assert 'request-accounting.json' in a['files']
    ledger=json.loads(files[a['files']['request-accounting.json']]);assert ledger['status']=='PASS' and ledger['expected_total_delta']==ledger['observed_total_delta']==4
    for filename in ('identity-before.json','identity-after.json'):
     identity=json.loads(files[a['files'][filename]])
     for role in ('role_a','role_b'):
      node=identity[role];assert node['hashes']==runtime['roles'][role]['file_sha256'] and node['image_content_sha256']==runtime['roles'][role]['image_content_sha256']
      assert node['native_module_mapped'] and node['actor_start_identity_matched'] and node['runtime_guard']['armed'] and node['runtime_guard']['live_expandable_segments'] is False and node['runtime_guard']['pre_logits_sync'] is True
      if filename=='identity-after.json':assert all(node['observed_hook_minimum_counts'].get(key,0)>0 for key in ('pre_logits.entered','pre_logits.completed','base.all_gather.entered','base.all_gather.completed'))
     disabled=(identity['role_a']['actual_environment'].get('VLLM_DISABLED_KERNELS') or '').split(',')
     assert ('RocmGfx1151SkinnyFp8BlockScaledMMKernel' in disabled)==('-baseline-' in a['workload_id'])
 controls=json.loads(files['matched-C3-controls.public.json'])
 assert controls['attempts']==[a for a in report['attempts'] if a.get('control_cohort')] and controls['cohort']==report['control_cohort'] and controls['comparisons']==report['control_comparisons'] and controls['primary38_unchanged'] and controls['no_promotion_or_averaging']
 assert status['control_attempts_retained']==len(controls['attempts']) and status['control_setup_failures_retained']==len(controls['setup_failures'])
 control_csv=list(csv.DictReader(io.StringIO(files['control-attempt-metrics.csv'].decode())))
 assert control_csv==[row for row,a in zip(all_csv,report['attempts']) if a.get('control_cohort')]
 control_primary={a['workload_id']:a for a in controls['attempts'] if a['kind']=='control_original'}
 source=json.loads(files['source-provenance.json'])
 for failure in controls['setup_failures']:
  assert failure['kind']=='controller_setup_failure_before_benchmark' and failure['benchmark_requests']==0 and failure['model_or_performance_failure'] is False and failure['measured_row'] is False and failure['worker_proc_environ_authoritative'] is False
  assert all(source['inputs_by_public_alias'][artifact['source_alias']]['sha256']==artifact['sha256'] and source['inputs_by_public_alias'][artifact['source_alias']]['bytes']==artifact['bytes'] for artifact in failure['source_artifacts'])
  assert failure['failure_source_sha256'] in {artifact['sha256'] for artifact in failure['source_artifacts']}
 for c in controls['comparisons']:
  assert c['kind']=='fresh_matched_R6_longC3_control' and c['primary'] is False and c['replaces_primary'] is False
  if 'changes' in c:
   b=control_primary[c['baseline_id']];s=control_primary[c['candidate_id']]
   assert b['eligible'] and s['eligible'] and c['baseline_attempt_id']==b['attempt_id'] and c['candidate_attempt_id']==s['attempt_id']
   close(c['changes']['output_throughput_improvement_pct'],(s['metrics']['output_throughput']/b['metrics']['output_throughput']-1)*100)
   close(c['changes']['tpot_reduction_pct'],(1-s['metrics']['mean_tpot_ms']/b['metrics']['mean_tpot_ms'])*100)
 review=json.loads(files['regression-review.public.json'])
 expected_flagged=flagged_comparisons(report['comparisons']);assert review['flagged_case_ids']==[c['workload_id'] for c in expected_flagged]
 assert review['primary_metrics_unchanged'] is True and status['pending_regression_disposition_case_ids']==review['pending_case_ids']
 assert len(review['cases'])==len(expected_flagged) and [c['case_id'] for c in review['cases']]==review['flagged_case_ids']
 derived_pending=[c['case_id'] for c in review['cases'] if c['root_disposition'] is None]
 assert review['pending_case_ids']==derived_pending and review['all_flagged_cases_have_actual_disposition']==(not derived_pending)
 by_id={a['attempt_id']:a for a in report['attempts']}
 for case,c in zip(review['cases'],expected_flagged):
  assert case['case_id']==c['workload_id'] and case['primary_status']==c['status'] and case['primary_changes']==c.get('changes',{}) and case['observed_regression_metrics']==c.get('observed_regression_metrics',[]) and case['primary_metrics_replaced'] is False
  if case['case_id']=='S1-dspark-long-C3':assert case['related_control_setup_failure_ids']==[failure['setup_failure_id'] for failure in controls['setup_failures']]
  expected_related=[a for a in report['attempts'] if a['workload_id'] in {c['baseline_id'],c['candidate_id']}]
  assert [a['attempt_id'] for a in case['all_corresponding_attempts']]==[a['attempt_id'] for a in expected_related]
  for ref in case['all_corresponding_attempts']:
   a=by_id[ref['attempt_id']];assert ref['source_hashes']==a['source_hashes'] and ref['public_files']==a['files'] and ref['primary']==a['primary'] and ref['kind']==a['kind'] and ref['workload_id']==a['workload_id']
  disposition=case['root_disposition']
  if disposition:
   assert len(disposition['attempt_refs'])==len({r['attempt_id'] for r in disposition['attempt_refs']})
   assert set(disposition)=={'case_id','status','disposition','reason','threshold_pct','attempt_refs'} and disposition['case_id']==case['case_id'] and disposition['threshold_pct']==1.0
   assert all(isinstance(disposition[k],str) and disposition[k].strip() for k in ('status','disposition','reason')) and not re.search(r'pending|awaiting|unresolved|unreviewed|^open$|todo',disposition['status'],re.I)
   assert {a['attempt_id'] for a in expected_related}.issubset({r['attempt_id'] for r in disposition['attempt_refs']})
   for ref in disposition['attempt_refs']:
    a=by_id[ref['attempt_id']];assert ref['source_hashes']==a['source_hashes'] and ref['public_files']==a['files'] and ref['primary']==a['primary'] and ref['kind']==a['kind'] and ref['workload_id']==a['workload_id']
  elif manifest['mode']=='final':raise AssertionError('Final packet lacks actual root disposition: '+case['case_id'])
 if manifest['mode']=='final':
  assert review['all_flagged_cases_have_actual_disposition'] and not review['pending_case_ids']
  assert status['status']=='FINAL_ACCEPTED_PUBLIC_PACKET' and len(valid)==38 and status['performance_accepted'] and manifest['acceptance_source_sha256']
  a=json.loads(files['performance-acceptance.public.json']);assert a['source_file_sha256']==manifest['acceptance_source_sha256'] and a['performance_accepted'] and a['pair_equivalence_verified'] and a['transport_equivalence_verified']
  assert a['regression_dispositions']==[c['root_disposition'] for c in review['cases']]
  source=json.loads(files['source-provenance.json'])
  assert a['source_file_sha256']==source['inputs_by_public_alias']['actual_root_performance_acceptance']['sha256']
  assert a['final_results_sha256']==source['authoritative_report_sha256'] and a['final_reader_sha256']==source['authoritative_reader_sha256']
  assert a['baseline_compatibility_audit_sha256']==report['baseline_compatibility_audit_sha256']==source['inputs_by_public_alias']['selected_baseline_compatibility']['sha256']
  assert a['source_revision']==SOURCE and a['native_sha256']==NATIVE and a['provider_sha256']==PROVIDER and a['package_manifest_sha256']==PACKAGE
 else:assert status['status']=='INCOMPLETE_LOCAL_STAGING_NOT_ACCEPTED' and not status['performance_accepted'] and 'performance-acceptance.public.json' not in files
 print(json.dumps({'status':status['status'],'verified_attachment_integrity':True,'valid_rows':len(valid),'required_rows':38,'attempts':len(report['attempts']),'manifest_sha256':digest(files['manifest.json'])}))

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=Path);p.add_argument('--mode',choices=['staging','final']);p.add_argument('--output',type=Path);p.add_argument('--acceptance',type=Path);p.add_argument('--acceptance-sha256');p.add_argument('--verify',type=Path);args=p.parse_args()
 try:
  if args.verify:verify(args.verify)
  else:assert args.inputs and args.mode and args.output;build(args)
 except (AssertionError,KeyError,ValueError,OSError) as error:raise SystemExit('REFUSED: '+str(error))
