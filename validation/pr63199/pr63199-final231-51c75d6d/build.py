#!/usr/bin/env python3
"""Offline, stdlib-only final231 attachment builder/verifier. Never launches GPU work."""
import argparse, copy, csv, hashlib, io, itertools, json, math, re, shutil, statistics
from collections import Counter
from pathlib import Path

N=[512,1024,1536,2048,2176,3072,4096,6144,8192,12288,16384]
K=[1024,2048,4096,6144,8192,12288,16384]
ROLES={'head':'role_a','worker':'role_b'}
STAGING={0:'Direct',1:'Packed',2:'BF16'}
POLICY='2c139199102362d672763321c1b034814d6bc69fad7faec262cc215d0cd3f3d4'
NATIVE='891ad67085e0f448d48230cf13bdb946df936fa2fc69b3d0fda00188499ae17f'
COMMIT='51c75d6d2e2001dbba01cb03b9e10f50907e5dad'
METHOD='98819987ecdf57fd9d36559148591653b31da2b6743f0d69ef7ee857cea8275e'
PRIVATE=[r'\b(?:\d{1,3}\.){3}\d{1,3}\b',r'/(?:home|mnt|opt|probe|tmp|var/tmp)/[A-Za-z0-9_.-]+',r'local'+'host/',r'\b(?:frame|halo|mint)[-_]?\d+\b',r'\b[A-Za-z0-9_.-]+@[A-Za-z0-9_.-]+\b',r'ken'+'eoneth']

def digest(b): return hashlib.sha256(b).hexdigest()
def load(p): return json.loads(Path(p).read_text())
def encode(x): return (json.dumps(x,indent=2,allow_nan=False)+'\n').encode()
def csv_bytes(rows,fields):
 s=io.StringIO(newline='');w=csv.DictWriter(s,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows);return s.getvalue().encode()
def alias(x):
 if isinstance(x,dict):return {k:alias(v) for k,v in x.items()}
 if isinstance(x,list):return [alias(v) for v in x]
 return ROLES.get(x,x) if isinstance(x,str) else x

def groups(rows):
 native=[r for r in rows if r['actual_route']=='native']
 a=lambda r:r['original_selected_kernel']=='AiterFp8BlockLinearKernel'
 return {'all231_including_3_labeled_fallbacks':rows,'native228':native,
 'protected_AITER_fallback3':[r for r in rows if r['actual_route']=='fallback'],
 **{name+'_native':[r for r in native if STAGING[r['actual_AUTO'][4]]==name] for name in ('BF16','Packed','Direct')},
 **{'original_class_'+name:[r for r in rows if r['original_selected_kernel']==name] for name in ('AiterFp8BlockLinearKernel','TritonFp8BlockLinearKernel')},
 **{'M'+str(m):[r for r in rows if r['m']==m] for m in (6,7,8)},
 'native_with_original_AITER21':[r for r in native if a(r)],'native_with_original_Triton207':[r for r in native if not a(r)]}
def aggregate(rows):
 def one(rs):
  speed=[r['broad']['speedup'] for r in rs]; original=[r['broad']['mean_us']['original'] for r in rs];policy=[r['broad']['mean_us']['policy'] for r in rs]
  return dict(rows=len(rs),arithmetic_mean_speedup=statistics.mean(speed),geometric_mean_speedup=math.exp(statistics.mean(map(math.log,speed))),min_speedup=min(speed),max_speedup=max(speed),arithmetic_mean_original_us=statistics.mean(original),arithmetic_mean_policy_us=statistics.mean(policy),ratio_of_mean_latencies=statistics.mean(original)/statistics.mean(policy),policy_slower_rows=sum(v<1 for v in speed))
 return {name:one(rs) for name,rs in groups(rows).items()}
def close(a,b):
 if isinstance(a,dict): assert a.keys()==b.keys(),(a.keys(),b.keys());[close(a[k],b[k]) for k in a]
 elif isinstance(a,list):assert len(a)==len(b);[close(x,y) for x,y in zip(a,b)]
 elif isinstance(a,(float,int)) and not isinstance(a,bool):assert math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12),(a,b)
 else:assert a==b,(a,b)

def validate_rows(rows):
 assert len(rows)==231 and {(r['m'],r['n'],r['k']) for r in rows}==set(itertools.product((6,7,8),N,K))
 assert Counter(r['actual_route'] for r in rows)=={'native':228,'fallback':3}
 assert Counter(r['original_selected_kernel'] for r in rows)=={'AiterFp8BlockLinearKernel':24,'TritonFp8BlockLinearKernel':207}
 assert Counter(STAGING[r['actual_AUTO'][4]] for r in rows if r['actual_route']=='native')=={'BF16':99,'Packed':55,'Direct':74}
 assert Counter(r['cohort_role'] for r in rows)=={'role_a':116,'role_b':115}
 graphs=[]
 for r in rows:
  assert r['state']=='PASS' and r['correctness']=='PASS_BEFORE_TIMING'
  assert r['actual_AUTO']==r['AUTO'] and r['expected_route']==r['actual_route']
  assert r['original_selected_kernel']==r['fallback_class']==r['expected_original_from_unchanged385']
  assert r['policy_selected_kernel']=='RocmGfx1151SkinnyFp8BlockScaledMMKernel'
  expected={'native_custom_op':1,'fallback_method':0} if r['actual_route']=='native' else {'native_custom_op':0,'fallback_method':1}
  assert r['eager_route_probe']==expected
  assert (r['actual_route']=='fallback')==((r['n'],r['k'])==(4096,12288))
  A,B,As,Bs=r['prepared_tensors'];assert A['shape']==[r['m'],r['k']] and A['stride']==[r['k'],1]
  assert B['shape']==[r['n'],r['k']] and B['stride']==[r['k']+256,1]
  assert As['shape']==[r['m'],r['k']//128] and Bs['shape']==[r['n']//128,r['k']//128]
  assert A['dtype']==B['dtype']=='torch.float8_e4m3fn' and As['dtype']==Bs['dtype']=='torch.float32'
  for e in r['errors'].values():
   assert e['outside_existing_tolerance']==e['nonfinite_actual']==e['nonfinite_reference']==e['nonfinite_error_pairs']==0
   assert e['finite_error_pairs']==r['m']*r['n']
  b=r['broad'];assert [b[k] for k in ('calls','replays','rounds')]==[16,8,1]
  assert b['order']==(['original','policy'] if r['global_index']%2==0 else ['policy','original'])
  for route in ('original','policy'): assert len(b['samples_us'][route])==1;close(b['mean_us'][route],statistics.mean(b['samples_us'][route]));assert b['mean_us'][route]>0
  close(b['speedup'],b['mean_us']['original']/b['mean_us']['policy'])
  assert 'long_recheck' not in r
  if r['actual_route']=='native':assert b['speedup']>1.05
  if 'changed_input_graph' in r:
   g=r['changed_input_graph'];assert g['state']=='PASS_CHANGED_INPUT_BEFORE_TIMING' and g['same_input_pointers']
   assert g['graph_vs_eager_tolerance']==g['reference_tolerance']==[.05,.1]
   for rr in g['errors'].values():
    assert rr['changed_output']
    for e in (rr['graph_vs_eager'],rr['graph_vs_FP32_reference']):assert e['outside_existing_tolerance']==e['nonfinite_actual']==e['nonfinite_reference']==0
   graphs.append((r['m'],r['n'],r['k']))
 assert set(graphs)=={(6,512,1024),(7,2176,8192),(8,1536,8192),(6,4096,12288)}

def matrices(rows):
 by={(r['m'],r['n'],r['k']):r for r in rows};out={}
 for m in (6,7,8):
  for name in ('original-us','policy-us','speedup','actual-route','original-backend','AUTO-staging'):
   s=io.StringIO(newline='');w=csv.writer(s,lineterminator='\n');w.writerow(['N/K']+K)
   for n in N:
    vals=[]
    for k in K:
     r=by[m,n,k];vals.append(r['broad']['mean_us']['original'] if name=='original-us' else r['broad']['mean_us']['policy'] if name=='policy-us' else r['broad']['speedup'] if name=='speedup' else r['actual_route'] if name=='actual-route' else r['original_selected_kernel'] if name=='original-backend' else STAGING[r['actual_AUTO'][4]])
    w.writerow([n]+vals)
   out[f'matrices/M{m}-{name}.csv']=s.getvalue().encode()
 return out

def source_reference(data):
 # Keep all code except container installation-prefix literals. This is non-executable review text.
 text=data.decode();prefix='/'+'opt/'
 text=re.sub(prefix+'vllm/uvenv','${PYTHON_ENV}',text)
 text=re.sub(prefix+'vllm-s2-r2','${ALTERNATE_PACKAGE_ROOT}',text)
 text=re.sub(prefix+'vllm-s2','${PACKAGE_ROOT}',text)
 return text.encode()

def privacy(files):
 for name,data in files.items():
  text=data.decode()
  for p in PRIVATE:assert not re.search(p,text,re.I),(name,p)

def build(index,out):
 assert not out.exists(),'Use a fresh destination'
 paths={k:Path(v) for k,v in load(index).items()};before={k:p.read_bytes() for k,p in paths.items()};raw=lambda k:json.loads(before[k])
 files={};transforms={};put=lambda n,b:files.__setitem__(n,b)
 rows=alias(raw('final_rows'));validate_rows(rows);put('all231-rows.json',encode(rows));transforms['all231-rows.json']='Recursive exact-value role alias substitution only; every other key/value retained'
 close(aggregate(rows),raw('final_aggregates'));put('aggregate231.json',before['final_aggregates'])
 broad=list(csv.DictReader(io.StringIO(before['final_csv'].decode())));assert len(broad)==231
 for r in broad:r['role']=ROLES[r['role']]
 put('final231-broad.csv',csv_bytes(broad,list(broad[0])));transforms['final231-broad.csv']='Only role-column value aliases and LF CSV serialization; numeric cell strings unchanged'
 put('case-plan.json',encode(alias(raw('case_plan'))))
 audit=raw('final_audit');assert audit['source_policy_commit']==COMMIT and audit['source_policy_sha256']==POLICY and audit['native_unchanged']==NATIVE
 put('FINAL231_AUDIT.json',before['final_audit'])
 for name,data in matrices(rows).items():
  # Verify exact matrix values against the canonical complete matrices before writing.
  original=before['matrix_'+Path(name).name];assert list(csv.reader(io.StringIO(data.decode())))==list(csv.reader(io.StringIO(original.decode())))
  put(name,original)
 for name,key in [('selected-policy.py','policy'),('benchmark_w8a8_blockscale_skinny.py','benchmark'),('wall_timer_adapter.py','timer')]:put('sources/'+name,before[key])
 assert digest(before['policy'])==POLICY
 for k in ('driver','configured_helper','base14_helper','staged19_helper'):
  name='source-references/'+paths[k].name+'.txt';put(name,source_reference(before[k]));transforms[name]='Container installation-prefix literals replaced with named placeholders only; non-executable reference; original and public hashes both recorded'
 # Preserve every isolated/configured and robustness sample, including losses.
 for key,name in [('selection_isolated_csv','selection/isolated-all-arms.csv'),('selection_pressure_csv','selection/robustness-all-samples.csv')]:
  rr=list(csv.DictReader(io.StringIO(before[key].decode())))
  for r in rr:r['role']=ROLES[r['role']]
  put(name,csv_bytes(rr,list(rr[0])));transforms[name]='Only role-column value aliases and LF CSV serialization; numeric/sample strings unchanged'
 summary=raw('selection_summary');summary.pop('cohorts');summary.pop('release');put('selection/summary.json',encode(summary))
 # Complete bounded study result rows and calibration retained, process/infrastructure metadata omitted.
 selection={}
 for key in paths:
  if key.startswith('study_'):
   x=raw(key);selection[key]={'results':alias(x['results'])}
   for field in ('cases','contexts','pressure_orders','rows','routes','timing','pressure_calibration','correctness','joint_clock','scope','state','unit_pressure_samples_us'):
    if field in x:selection[key][field]=alias(x[field])
 put('selection/full-result-projection.json',encode(selection))
 # Qualified environment values inherited unchanged; no image tags, origins, device names or infrastructure ids.
 retained=raw('retained_timer');env={k:retained[k] for k in ('python','native_hashes','dependencies','gpu','arch','cu','lds','environment')};env['environment']['HSA_TOOLS_LIB']=None
 env.update(dependency_basis='Unchanged coherent dependency/native surface; exact whole-package validation before each final231 role',selected_source_commit=COMMIT,selected_provider_sha256=POLICY,installed_provider_sha256='ac6d02147249a76b90c64320244805af2c5d32d052255a67bbea9614e23bb781',installed_3971_manifest_sha256='25da3b48e5a29a4393cc1f9b0db317f6ed9296cba84958ae0db008ef248f6a90',selected_3971_reference_sha256='47691dca4a6e6586dcf3811cf8d8458f467b5dfb57e86722696060da2e245ecd',selected_reference_was_installed_for_this_cohort=False,unchanged_other_package_files=3970)
 roleproof={}
 for role in ('head','worker'):
  x=raw('role_'+role);overlay=x['exact_policy_overlay'];assert overlay['policy_sha256']==POLICY and overlay['method_AST_sha256']==METHOD and overlay['class_object_preserved'] and overlay['only_method_and_type_import_semantics_changed']
  roleproof[ROLES[role]]={k:x[k] for k in ('state','script_sha256','began_utc','finished_utc','completed_cases','installed_package_manifest','exact_policy_overlay')}
 env['execution_roles']=roleproof;put('environment-provenance.json',encode(env))
 launch=raw('launch');commands={}
 for role,argv in launch['commands'].items():
  converted=[]
  for arg in argv:
   if arg==launch['remote_root'] or arg.startswith(launch['remote_root']+'/'):arg='${ARTIFACT_DIR}'+arg[len(launch['remote_root']):]
   elif arg.endswith('/bin/python') and arg.startswith('/'):arg='${PYTHON}'
   elif arg.startswith('/') and arg==argv[argv.index('--package-root')+1]:arg='${PACKAGE_ROOT}'
   converted.append(arg)
  commands[ROLES[role]]=converted
 protocol={'recorded_commands_normalized':commands,'normalization':'Only executable/package/staging paths replaced by named variables; historical head/worker role tokens are structural labels, not hostnames','broad':raw('case_plan')['timing'],'long_recheck':raw('case_plan')['long_recheck'],'long_rechecks_triggered':0,'correctness':{'rtol':.05,'atol':.1,'reference':'FP32 dequantized matmul','A':'contiguous prepared FP8 activation; row pitch K','B':'prepared FP8 weight with row pitch K+256','scales':'FP32 block scales; block size128','output':'BF16','comparison':'All three policy/original/reference pairs before timing'},'warmup':'3 eager batches and3 captured graph replays before8 measured replays, identical retained timer','measurement_limit':'Synchronized wall time per captured call; includes host replay launch and synchronization overhead; not device-kernel attribution','role_partition':'Disjoint116/115 rows; each row compares original and policy on the same execution role; no cross-role baseline subtraction','route_probe':'One actual eager provider call per row; wrappers restored before graphs/timing; no claim of GPU invocation fractions','full_E2E_or_model_accuracy_claimed':False}
 put('command-protocol.json',encode(protocol))
 put('coverage.json',encode({'retained_catalogue':{'M':[1,2,3,4,5],'rows':385,'bundle':'../pr63199-redo-307d60c3/','csv_sha256':digest(before['retained_csv']),'rerun_for_this_bundle':False},'added_catalogue':{'M':[6,7,8],'rows':231,'native':228,'fallback':3},'disjoint_shape_total':616,'native_shape_total':613,'fallback_shape_total':3,'not_additional_shape_counts':['overlapping tuned40 repeat','focused151 tests','focused14 source checks','direct21 and19 diagnostics','bounded configured/heldout/pressure alternatives'],'cross_cohort_performance_pooled':False,'identical_physical_device_across_cohorts_claimed':False}))
 old=list(csv.DictReader(io.StringIO(before['retained_csv'].decode())));assert len(old)==385 and len({(r['m'],r['n'],r['k']) for r in old})==385 and {int(r['m']) for r in old}==set(range(1,6))
 assert digest(before['retained_csv'])=='fc5b750a60a2a0c24a9c4b0ebde0d36ce685be113d87aaece14bd2612e26bbfa'
 put('README.md',Path(__file__).with_name('README.template.md').read_bytes())
 put('README.template.md',Path(__file__).with_name('README.template.md').read_bytes());put('build.py',Path(__file__).read_bytes())
 identities={k:{'bytes':len(b),'sha256':digest(b)} for k,b in before.items()}
 provenance={'schema':'pr63199-final231-public-v1','inputs_by_public_alias':identities,'field_transformations':transforms,'other_transformations':{'case-plan.json':'Role aliases only','FINAL231_AUDIT.json':'Byte-identical; already contains only result/count/hash metadata','aggregate231.json':'Byte-identical; independently recomputed','matrices/':'18 byte-identical canonical matrices; checked against public rows','selection/summary.json':'Drop private cohort-location and release-location fields only','selection/full-result-projection.json':'All result rows and available protocol/calibration values retained; omit top-level process/source/infrastructure metadata','environment-provenance.json':'Explicit public hardware/dependency/hash/flag and role-proof field projection; omit origins, process IDs, machine/container/image identifiers','command-protocol.json':'Explicit path normalization to variables; no inference work performed','coverage.json':'Disjoint shape counts only; no pooled speedup'},'publication':False}
 put('source-provenance.json',encode(provenance));privacy(files)
 for k,p in paths.items():assert p.read_bytes()==before[k],('Input changed during packaging',k)
 manifest={'schema':'pr63199-final231-public-manifest-v1','source_commit':COMMIT,'provider_sha256':POLICY,'native_sha256':NATIVE,'outputs':{n:{'sha256':digest(b),'bytes':len(b)} for n,b in sorted(files.items())},'hash_convention':'manifest excludes itself and SHA256SUMS; SHA256SUMS includes manifest and excludes itself'}
 put('manifest.json',encode(manifest));put('SHA256SUMS',''.join(digest(b)+'  '+n+'\n' for n,b in sorted(files.items())).encode())
 out.mkdir(parents=True)
 for n,b in files.items():p=out/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
 verify(out)

def verify(root):
 manifest=load(root/'manifest.json');expected=set(manifest['outputs'])|{'manifest.json','SHA256SUMS'}
 actual={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()};assert expected==actual,(expected-actual,actual-expected)
 files={n:(root/n).read_bytes() for n in actual};privacy(files)
 for n,spec in manifest['outputs'].items():assert digest(files[n])==spec['sha256'] and len(files[n])==spec['bytes'],n
 checks={line.split('  ',1)[1]:line.split('  ',1)[0] for line in files['SHA256SUMS'].decode().splitlines()}
 assert set(checks)==actual-{'SHA256SUMS'}
 for n,h in checks.items():assert digest(files[n])==h,n
 rows=load(root/'all231-rows.json');validate_rows(rows);close(aggregate(rows),load(root/'aggregate231.json'))
 by={(r['m'],r['n'],r['k']):r for r in rows}
 csvrows=list(csv.DictReader(io.StringIO(files['final231-broad.csv'].decode())));assert len(csvrows)==231
 for c in csvrows:
  r=by[int(c['m']),int(c['n']),int(c['k'])]
  assert c['role']==r['role'] and c['actual_route']==r['actual_route'] and c['original_backend']==r['original_selected_kernel'] and c['staging']==STAGING[r['actual_AUTO'][4]]
  for name,key in [('original_us','original'),('policy_us','policy')]:close(float(c[name]),r['broad']['mean_us'][key])
  close(float(c['speedup']),r['broad']['speedup']);assert c['raw_outputs_sha256']==r['raw_outputs_sha256']
 for n,b in matrices(rows).items():assert list(csv.reader(io.StringIO(files[n].decode())))==list(csv.reader(io.StringIO(b.decode()))),n
 assert digest(files['sources/selected-policy.py'])==POLICY
 assert load(root/'environment-provenance.json')['native_hashes']['_rocm_C.abi3.so']==NATIVE
 assert len(list(csv.DictReader(io.StringIO(files['selection/robustness-all-samples.csv'].decode()))))==135
 assert load(root/'coverage.json')['disjoint_shape_total']==616
 print(json.dumps({'verified':True,'rows':231,'native':228,'fallback':3,'matrices':18,'robustness_route_samples':135,'output_files':len(actual),'manifest_sha256':digest(files['manifest.json'])}))

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=Path);p.add_argument('--output',type=Path);p.add_argument('--verify',type=Path);a=p.parse_args()
 if a.verify:assert not a.inputs and not a.output;verify(a.verify)
 else:assert a.inputs and a.output;build(a.inputs,a.output)
