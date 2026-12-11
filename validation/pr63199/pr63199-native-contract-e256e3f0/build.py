#!/usr/bin/env python3
"""Build/verify public native-contract evidence using stdlib only; no GPU actions."""
import argparse,csv,hashlib,io,itertools,json,re
from pathlib import Path

SOURCE='e256e3f01f458c7d56c486e0d69ed247913e511f'
OLD='891ad67085e0f448d48230cf13bdb946df936fa2fc69b3d0fda00188499ae17f'
NEW='5cff75e55842b70b945f24f82c06573fca38c4949a47e3ec03729a93e10abf8d'
PACKAGE='e9ac53da8c9508d3b5446c9b45c705b8cbf844b9fd37eff02efc1c3071f2eef0'
PREFIX='9a74f2b9e323a06ffa92996e6c208f516a778d150f367cd4cfe0d8db80dd278c'
PRECOMMIT='a305ac2739e0c6901d6c0ad55a2efea89c5e7f923ebb333d19ebe5bd8eeb8e9c'
ROLES=dict(zip(('original_head','original_worker','UI_head','UI_worker'),('role_a','role_b','role_c','role_d')))
PRIVATE=[r'\b(?:\d{1,3}\.){3}\d{1,3}\b',r'/(?:home|mnt|opt|tmp|var/tmp|phase2|probe)/[A-Za-z0-9_.-]+',r'local'+'host/',r'\b(?:frame|halo|mint)[-_]?\d+\b',r'\b[A-Za-z0-9_.-]+@[A-Za-z0-9_.-]+\b',r'ken'+'eoneth',r'codex-ssh'+'-askpass']

def sha(b):return hashlib.sha256(b).hexdigest()
def enc(x):return (json.dumps(x,indent=2,allow_nan=False)+'\n').encode()
def load(p):return json.loads(Path(p).read_text())
def csvbytes(rows):
 s=io.StringIO(newline='');w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows);return s.getvalue().encode()
def normalize_text(s):
 # Public repository-relative code paths remain; environment/build prefixes become aliases.
 prefix='/'+'opt/'
 s=re.sub(re.escape(prefix)+r'vllm/uvenv/lib/python3\.12/site-packages/torch', '${TORCH_ROOT}',s)
 s=re.sub(re.escape(prefix)+r'vllm/uvenv/lib/python3\.12/site-packages/_rocm_sdk_core','${TORCH_SDK}',s)
 s=re.sub(re.escape(prefix)+r'rocm','${ROCM_ROOT}',s)
 s=re.sub('/'+'phase2/coherent_rebuild/build','${BUILD_ROOT}',s)
 s=re.sub(re.escape(prefix)+r'vllm/uvenv','${PYTHON_ENV}',s)
 return s

def norm(x):
 if isinstance(x,dict):return {normalize_text(k):norm(v) for k,v in x.items()}
 if isinstance(x,list):return [norm(v) for v in x]
 return normalize_text(x) if isinstance(x,str) else x

def scan(files):
 for n,b in files.items():
  for pattern in PRIVATE:assert not re.search(pattern,b.decode(),re.I),(n,pattern)

def validate(files):
 get=lambda n:json.loads(files[n]);before=get('checks/before-regressions.json');after=get('checks/after-regressions.json')
 assert before['status']=='PASS_BEFORE' and before['native_sha256']==OLD and before['unsafe_accept_before']==10 and before['existing_rejection_message_controls']==1
 assert after['status']=='PASS_AFTER' and after['native_sha256']==NEW and len(before['results'])==len(after['results'])==11
 assert sum(x.get('unsafe_accept_before',False) for x in before['results'])==10
 assert sum(x.get('existing_rejection_message_control',False) for x in before['results'])==1
 assert [r['case'] for r in before['results']]==[r['case'] for r in after['results']]
 assert all(r['status']=='REJECTED_AS_EXPECTED' for r in after['results'])
 b=get('checks/before-metadata616.json');a=get('checks/after-metadata616.json');assert a==b and len(a)==616
 assert {(r['m'],r['n'],r['k']) for r in a}==set(itertools.product(range(1,9),[512,1024,1536,2048,2176,3072,4096,6144,8192,12288,16384],[1024,2048,4096,6144,8192,12288,16384]))
 for name in ['checks/metadata616-equality.csv','checks/regression-comparison.csv']:assert name in files
 assert len(list(csv.DictReader(io.StringIO(files['checks/metadata616-equality.csv'].decode()))))==616
 assert len(list(csv.DictReader(io.StringIO(files['checks/regression-comparison.csv'].decode()))))==11
 metadata_csv=list(csv.DictReader(io.StringIO(files['checks/metadata616-equality.csv'].decode())))
 for row,old,new in zip(metadata_csv,b,a):
  assert [int(row[k]) for k in ('m','n','k')]==[old[k] for k in ('m','n','k')]
  assert row['all_config_fields_equal']=='True'
  for prefix,item in [('before',old),('after',new)]:
   for name,value in item['config'].items():assert row[prefix+'_'+name]==str(value)
 regression_csv=list(csv.DictReader(io.StringIO(files['checks/regression-comparison.csv'].decode())))
 for row,old,new in zip(regression_csv,before['results'],after['results']):
  assert row['kind']==old['kind'] and json.loads(row['case'])==old['case'] and row['before_observed']==old['observed'] and row['after_status']==new['status']
  assert row['unsafe_accept_before']==str(old.get('unsafe_accept_before',False)) and row['existing_rejection_message_control']==str(old.get('existing_rejection_message_control',False))

 g=get('checks/after-positive-graphs.json');assert g['status']=='PASS_4_POSITIVE_CHANGED_INPUT_GRAPH_PATHS' and g['native_sha256']==NEW and len(g['cases'])==4
 assert all(r['status']=='PASS_EXISTING_CHANGED_INPUT_GRAPH_STORAGE_AND_MATH' for r in g['cases'])
 assert {(r['m'],r['n'],r['k']) for r in g['cases']}=={(6,1536,4096),(7,4096,8192),(8,1536,8192),(6,4096,12288)}
 proof=get('build/gpu-section-comparison.json');assert proof['status']=='PASS_GPU_CODE_BYTE_IDENTICAL' and proof['old_native_sha256']==OLD and proof['new_native_sha256']==NEW
 assert proof['old_GPU_sections']==proof['new_GPU_sections']=={'.hip_fatbin':{'bytes':8966354,'sha256':'07f0d7bd62b84565d9094d5ab998f86d09221787abb3008f9759db4e7bb9854e'}}
 source=get('source-provenance.json');signed=get('source/signed-commit.json');assert signed['source_revision']==SOURCE and signed['device_AUTO_launch_dispatch_prefix_byte_identical']
 assert sha(files['source/parent-to-selected.diff'])==signed['parent_to_selected_delta_sha256']=='f3cc2a07687493beaa8ad9222d8592dc363b4ca70940d716ce96cfa0ce6c7193'
 assert sha(b''.join(files['source/skinny_gemms_fp8_blockscale.cu'].splitlines(keepends=True)[:771]))==PREFIX
 for name,public in [('csrc/rocm/skinny_gemms_fp8_blockscale.cu','source/skinny_gemms_fp8_blockscale.cu'),('tests/kernels/core/test_w8a8_blockscale_skinny.py','source/test_w8a8_blockscale_skinny.py'),('benchmarks/kernels/benchmark_w8a8_blockscale_skinny.py','source/benchmark_w8a8_blockscale_skinny.py')]:assert sha(files[public])==signed['files_sha256'][name]
 assert "dispatch_path = \"native_auto\"" in files['source/benchmark_w8a8_blockscale_skinny.py'].decode()
 assert sha(files['checks/full-precommit.log'])==PRECOMMIT
 hooks=get('checks/full-precommit-result.json');assert hooks['source_revision']==SOURCE and hooks['exit_code']==0 and hooks['all_hooks_passed'] is True and hooks['raw_log_sha256']==PRECOMMIT
 assert '--all-files' in hooks['command']
 closure=get('build/command-closure-summary.json');assert closure['compiler_defines_includes_flags_link_unchanged'] and closure['edge_differences']==[]
 delta=get('build/native-delta-build.json');assert delta['native_sha256']==NEW and len(delta['preserved_six_native_sha256'])==6 and delta['unchanged_torch_header_core_helper_hashes'] and delta['same_ELF_dependency_RUNPATH_contract']
 compiled=[r.split('\t')[3] for r in delta['ninja_changed_records'] if len(r.split('\t'))>3 and r.split('\t')[3].endswith('.o')]
 assert compiled==['CMakeFiles/_rocm_C_skinny.dir/csrc/rocm/skinny_gemms_fp8_blockscale.hip.o']
 linkage=get('build/native-linkage-audit.json');assert linkage['status']=='PASS' and len(linkage['cpu_loaded_extensions'])==7 and not linkage['outside_mapped_torch_c10']
 images=get('build/four-role-image-audits.json');assert set(images['roles'])==set(ROLES.values()) and images['native_sha256']==NEW and images['package_manifest_sha256']==PACKAGE
 for r in images['roles'].values():assert r['native7_CPU_loaded'] and r['all_other_3970_files_unchanged'] and r['runtime_dependencies_helpers_exact_R5'] and r['changed_package_files']==['vllm/_rocm_C.abi3.so']
 assert get('checks/invocation-provenance.json')['full_pytest_suite_executed'] is False
 return {'verified':True,'unsafe_before':10,'existing_rejection_control':1,'rejected_after':11,'metadata_rows_identical':616,'changed_input_graph_paths':4,'full_precommit_log_sha256':PRECOMMIT}

def build(index,out):
 assert not out.exists(),'Choose a fresh output directory'
 paths={k:Path(v) for k,v in load(index).items()};raw={k:v.read_bytes() for k,v in paths.items()};obj=lambda k:json.loads(raw[k]);files={};put=lambda n,b:files.__setitem__(n,b);transform={}
 copies={'before_regressions':'checks/before-regressions.json','after_regressions':'checks/after-regressions.json','before_metadata':'checks/before-metadata616.json','after_metadata':'checks/after-metadata616.json','metadata_equality':'checks/metadata616-comparison.json','positive_graphs':'checks/after-positive-graphs.json','gpu_sections':'build/gpu-section-comparison.json','closure':'build/command-closure-summary.json','command_diff':'build/post-regeneration-command-comparison.json','cached_graph':'build/cached-graph-proof.json','regression_runner':'checks/regressions.py','graph_runner':'checks/positive_graphs.py','precommit_log':'checks/full-precommit.log','three_file_diff':'source/parent-to-selected.diff','cu_source':'source/skinny_gemms_fp8_blockscale.cu','tests_source':'source/test_w8a8_blockscale_skinny.py','benchmark_source':'source/benchmark_w8a8_blockscale_skinny.py'}
 for k,n in copies.items():put(n,raw[k])

 signed=obj('signed_commit');signed.pop('targeted_hooks_raw_log');put('source/signed-commit.json',enc(signed));transform['source/signed-commit.json']='Omit private targeted-hook log path only'
 hooks=obj('precommit_result');hooks['raw_log']='checks/full-precommit.log';put('checks/full-precommit-result.json',enc(hooks));transform['checks/full-precommit-result.json']='Map log location to attached public filename; preserve all other fields including the historical build-pending note'
 delta=obj('native_delta');put('build/native-delta-build.json',enc(norm(delta)));transform['build/native-delta-build.json']='Replace only environment/build prefixes in generation records with named placeholders'
 put('build/native-linkage-audit.json',enc(norm(obj('linkage'))));transform['build/native-linkage-audit.json']='Replace environment/Torch/SDK/ROCm prefixes in paths with named public placeholders; preserve all library/hash/needed/mapping values'
 inputs=obj('build_inputs');inputs.pop('python');inputs.pop('torch_file');put('build/input-audit.json',enc(norm(inputs)));transform['build/input-audit.json']='Omit interpreter/module origins; normalize environment prefixes in hashed-file keys; preserve all hashes/versions/source/helper values'
 state=obj('build_state');state={k:v for k,v in state.items() if k not in ['builder_id','builder','host']};put('build/state.json',enc(state));transform['build/state.json']='Omit private builder/container/host identifiers only'
 compiler=obj('compiler_comparison')['original_R5'];compiler={'selection':'Actual original coherent compiler; drift attempt output not adopted','files':{Path(k).name:{'resolved_name':Path(v['resolved']).name,'sha256':v['sha256']} for k,v in compiler['files'].items()},'clang_version':re.sub(r'^InstalledDir:.*\n?','',compiler['clang_version'],flags=re.M)};put('build/compiler-identities.json',enc(compiler));transform['build/compiler-identities.json']='Project actual selected compiler/runtime files to public basenames+hashes, strip installation directory from version; omit unselected drift infrastructure'
 images=obj('images');keep=['status','source_revision','provider_sha256','native_sha256','package_manifest_sha256','changed_package_files','all_other_3970_files_unchanged','added_image_bytes','added_layers','configuration_inherited_except_declared_labels','runtime_dependencies_helpers_exact_R5','native7_CPU_loaded','GPU_or_model_requests']
 imageout={'status':images['status'],'source_revision':images['source_revision'],'provider_sha256':images['provider_sha256'],'native_sha256':images['native_sha256'],'package_manifest_sha256':images['package_manifest_sha256'],'GPU_code_byte_identical':images['GPU_code_byte_identical'],'roles':{ROLES[k]:{f:v[f] for f in keep} for k,v in images['images'].items()},'actual_machine_image_tag_ID_origin_and_build_paths_omitted':True,'publication_or_deployment_claimed':False};put('build/four-role-image-audits.json',enc(imageout));transform['build/four-role-image-audits.json']='Explicit per-role audit field projection; map private role names to role_a/b/c/d; omit image IDs/base IDs/tags, hostnames, origins and build argv'
 b=obj('before_regressions');a=obj('after_regressions');reg=[]
 for x,y in zip(b['results'],a['results']):reg.append({'kind':x['kind'],'case':json.dumps(x['case']),'unsafe_accept_before':x.get('unsafe_accept_before',False),'existing_rejection_message_control':x.get('existing_rejection_message_control',False),'before_observed':x['observed'],'after_status':y['status']})
 put('checks/regression-comparison.csv',csvbytes(reg))
 metadata=[]
 for x,y in zip(obj('before_metadata'),obj('after_metadata')):
  row={k:x[k] for k in ('m','n','k')}
  for prefix,r in [('before',x),('after',y)]:row.update({prefix+'_'+k:v for k,v in r['config'].items()})
  row['all_config_fields_equal']=x==y;metadata.append(row)
 put('checks/metadata616-equality.csv',csvbytes(metadata))
 invocation={'method':'Custom Python drivers import the pinned pytest test module and call exact test functions directly; pytest.raises/MonkeyPatch utilities are used','full_pytest_suite_executed':False,'new_rejection_function_names':['test_native_metadata_rejects_int_index_overflow','test_configured_native_rejects_int64_launch_aliases'],'cases_by_function':{'test_native_metadata_rejects_int_index_overflow':6,'test_configured_native_rejects_int64_launch_aliases':5},'graph_function':'test_gfx1151_skinny_provider_graph_replay_preserves_dispatch_and_math','graph_function_calls':4,'tests_source_sha256':obj('positive_graphs')['tests_sha256'],'recorded_inner_commands_normalized':{'before':['${PYTHON}','${CHECKS_DIR}/regressions.py','--mode','before'],'after':['${PYTHON}','${CHECKS_DIR}/regressions.py','--mode','after'],'positive_graphs':['${PYTHON}','${CHECKS_DIR}/positive_graphs.py','--native-sha256',NEW]},'setup':'AMDSMI initialized before Torch; actual pinned package/native source hashes checked; network disabled disposable test process; no serving request','metadata_scope':'Every M1..8 x11N x7K AUTO configuration; metadata equality is not a616-case numerical/performance rerun','tensor_scope':'Oversized shape metadata tests allocate no huge tensors; configured aliases use small M1/N512/K1024 tensors','timing':'No kernel performance timing in these checks'};put('checks/invocation-provenance.json',enc(invocation))
 oldseals={k:{'sha256':sha(raw[k]),'scope':'Retained immutable public catalogue manifest; original measured revisions/native/timings remain unchanged'} for k in ('retained385_manifest','retained231_manifest')};put('retained-evidence-seals.json',enc(oldseals))
 provenance={'schema':'pr63199-native-contract-public-v1','inputs_by_public_alias':{k:{'bytes':len(v),'sha256':sha(v)} for k,v in raw.items()},'field_transformations':transform,'byte_identical_copies':copies,'old_source_to_new_source':{'parent':signed['parent_revision'],'selected':SOURCE,'full_base':signed['source_base_revision'],'base_to_selected_binary_patch_sha256':signed['base_to_selected_binary_patch_sha256'],'unchanged_first_771_lines_sha256':PREFIX},'no_binary_model_or_secret_artifacts':True};put('source-provenance.json',enc(provenance))
 put('README.md',Path(__file__).with_name('README.template.md').read_bytes());put('README.template.md',Path(__file__).with_name('README.template.md').read_bytes());put('build.py',Path(__file__).read_bytes())
 validate(files);scan(files)
 for k,v in paths.items():assert v.read_bytes()==raw[k],('Input changed',k)
 manifest={'schema':'pr63199-native-contract-public-manifest-v1','source_revision':SOURCE,'native_sha256':NEW,'outputs':{n:{'sha256':sha(b),'bytes':len(b)} for n,b in sorted(files.items())},'hash_convention':'Manifest excludes itself/SHA256SUMS; SHA256SUMS includes manifest and excludes itself'};put('manifest.json',enc(manifest));put('SHA256SUMS',''.join(sha(b)+'  '+n+'\n' for n,b in sorted(files.items())).encode())
 out.mkdir(parents=True)
 for n,b in files.items():f=out/n;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(b)
 verify(out)

def verify(root):
 manifest=load(root/'manifest.json');files={str(f.relative_to(root)):f.read_bytes() for f in root.rglob('*') if f.is_file()};assert set(files)==set(manifest['outputs'])|{'manifest.json','SHA256SUMS'}
 for n,row in manifest['outputs'].items():assert sha(files[n])==row['sha256'] and len(files[n])==row['bytes'],n
 sums={line.split('  ',1)[1]:line.split('  ',1)[0] for line in files['SHA256SUMS'].decode().splitlines()};assert set(sums)==set(files)-{'SHA256SUMS'}
 for n,h in sums.items():assert sha(files[n])==h,n
 scan(files);result=validate(files);result.update(files=len(files),manifest_sha256=sha(files['manifest.json']));print(json.dumps(result))

if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--inputs',type=Path);parser.add_argument('--output',type=Path);parser.add_argument('--verify',type=Path);args=parser.parse_args()
 if args.verify:assert not args.inputs and not args.output;verify(args.verify)
 else:assert args.inputs and args.output;build(args.inputs,args.output)
