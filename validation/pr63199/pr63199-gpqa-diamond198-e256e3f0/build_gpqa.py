#!/usr/bin/env python3
"""Offline GPQA-only results export. No evaluation, host or network actions."""
import argparse,hashlib,json,sys,tarfile
from pathlib import Path
sys.dont_write_bytecode=True
from gpqa_public import *


def build(args):
 assert not args.output.exists(),'Choose a fresh output directory'
 index=json.loads(args.inputs.read_text());cohort=Path(index['cohort']).resolve();protocol_root=cohort/'protocol';cache={};inputs={};files={};missing=[];summaries={};contracts={}
 def read(path,alias):
  path=Path(path).resolve()
  if path not in cache:cache[path]=path.read_bytes()
  inputs[alias]={'bytes':len(cache[path]),'sha256':sha(cache[path])};return cache[path]
 def obj(path,alias):return json.loads(read(path,alias))
 def put(name,value):files[name]=value
 def archive(info,alias):
  data=read(info['archive'],alias);assert sha(data)==info['sha256']==info['source_archive']['sha256'] and len(data)==info['bytes']==info['source_archive']['bytes']
  with tarfile.open(fileobj=__import__('io').BytesIO(data),mode='r:gz') as tar:assert tar.getmembers()
  return {'bytes':len(data),'sha256':sha(data),'source_download_identical':True,'readable_complete_archive':True}
 authority=obj(cohort/'root-dedicated-accuracy-authorization.json','actual_execution_authority');prepared=read(cohort/'prepared-files.sha256','actual_prepared_inventory')
 assert authority['authorized'] is True and authority['protocol_sha256']==GPQA_PROTOCOL and authority['prepared_inputs_sha256']==sha(prepared)
 prepared_entries=prepared.decode().splitlines()
 for i,line in enumerate(prepared_entries):
  digest,name=line.split('  ',1);path=(cohort/name).resolve();assert path.is_relative_to(cohort) and sha(read(path,'prepared_input_'+str(i+1)))==digest
 history=[];amendment=authority.get('orchestration_metadata_amendment')
 for i,folder in enumerate(sorted((cohort/'orchestration-amendments').glob('*'))):
  if not folder.is_dir():continue
  entry={}
  for j,path in enumerate(sorted(folder.iterdir())):
   if path.is_file():entry[path.name]=sha(read(path,'orchestration_history_'+str(i+1)+'_input_'+str(j+1)))
  history.append(entry)
 if amendment:
  assert any(h.get('root-dedicated-accuracy-authorization.json')==amendment['prior_authority_sha256'] and h.get('sleep_inhibitors.py')==amendment['helper_before_sha256'] for h in history)
  assert sha(read(cohort/'sleep_inhibitors.py','actual_sleep_helper'))==amendment['helper_after_sha256'] and amendment['original_protocol_and_runtime_contract_unchanged'] is True
 execution_preparation={'actual_authority_sha256':sha(cache[(cohort/'root-dedicated-accuracy-authorization.json').resolve()]),'actual_prepared_inventory_sha256':sha(prepared),'verified_prepared_files':len(prepared_entries),'preserved_orchestration_history_by_alias':[{'input_'+str(i+1):digest for i,digest in enumerate(h.values())} for h in history],'protocol_and_runtime_contract_unchanged':True}
 put('execution-preparation.public.json',enc(execution_preparation))
 driver=read(protocol_root/'gpqa_api.py','canonical_driver');assert sha(driver)==GPQA_DRIVER
 frozen=obj(protocol_root/'protocol.frozen.json','frozen_protocol');assert sha(cache[(protocol_root/'protocol.frozen.json').resolve()])==GPQA_PROTOCOL
 for p in sorted(protocol_root.iterdir()):
  if p.is_file():read(p,'private_protocol_input_'+p.name)
 canonical=module(protocol_root/'gpqa_api.py','public_gpqa_only_frozen');questions=canonical.questions();assert len(questions)==198;qmap={q['index']:q for q in questions}
 put('protocol/prompt-identities.json',enc([{k:q[k] for k in ('index','prompt_sha256','permutation','correct_answer')} for q in questions]))
 public_frozen={k:v for k,v in frozen.items() if k not in ('stage','pilot_artifact','pilot_artifact_sha256','pilot_inspection_sha256','pilot_scope')};put('protocol/frozen.public.json',enc(public_frozen))
 live_contract=obj(cohort/'full-runtime-contract.json','runtime_contract');assert live_contract['source_revision']==SOURCE and live_contract['native_sha256']==NATIVE and live_contract['provider_sha256']==PROVIDER and live_contract['package_manifest_sha256']==PACKAGE
 assert authority['runtime_contract_sha256']==sha(cache[(cohort/'full-runtime-contract.json').resolve()])
 assert live_contract['pair']==index['expected_pair'] and live_contract['network']['link_mbps']==1000
 engine=live_contract['engine'];assert engine['actual_client_concurrency']==1 and engine['max_num_seqs']==8 and engine['max_model_len']==100000 and engine['gpu_memory_utilization']==.79 and engine['max_num_batched_tokens']==9216 and engine['speculation_mode']=='dspark'
 assert engine['speculative_config']=={'method':'dspark','num_speculative_tokens':5,'draft_sample_method':'greedy'} and engine['sampling']=={'temperature':0,'seed':0,'max_tokens':4096,'stream':False}
 contract_public={k:live_contract[k] for k in ('engine','source_revision','source_base_revision','candidate_patch_sha256','native_sha256','provider_sha256','package_manifest_sha256','package_files')};contract_public['matched_transport_mbps']=1000;contract_public['native_kernel_invocation_counts']='NOT_MEASURED'
 for provider in ('baseline','skinny'):
  directory=cohort/'evaluations'/provider;sessions=cohort/'sessions'/provider;rows=lines(read(directory/'records.jsonl',provider+'_records')) if (directory/'records.jsonl').exists() else [];exported=[];completed=set();latest={}
  for r in rows:
   q=qmap[r['index']];assert all(r[k]==q[k] for k in ('index','prompt_sha256','permutation','correct_answer'));assert r['messages']==q['messages'] and r['index'] not in completed
   expected={'model':'dsv4-flash','messages':q['messages'],'temperature':0,'seed':0,'stream':False,'max_tokens':4096};assert r['request']==expected
   public={k:r[k] for k in ('index','prompt_sha256','permutation','correct_answer','attempt','seconds','extracted_answer','correct','invalid','truncated','hit_token_cap','duration_unknown','error_body_unavailable_before_canonical_handler') if k in r};public['error']=text_error(r.get('error'));public['request_parameters']={k:r['request'][k] for k in ('temperature','seed','stream','max_tokens')};public['private_request_payload_sha256']=hashjson(r['request'])
   if r.get('error') is not None:public['original_error_sha256']=hashjson(r['error'])
   if r.get('error_body') is not None:public['error_body_omitted_sha256']=sha(r['error_body'].encode());public['error_body_bytes']=len(r['error_body'].encode())
   if 'response' in r:
    public['response']=response_projection(r['response']);assert public['response'].get('choices')==r['response'].get('choices') and public['response'].get('usage')==r['response'].get('usage')
    if not r.get('error'):
     choice=r['response']['choices'][0];text=choice['message'].get('content') or '';grade=gpqa_grade(text,q['correct_answer'],frozen['answer_pattern']);assert grade==canonical.grade(text,q['correct_answer'])
     assert all(r[k]==v for k,v in grade.items());assert r['truncated']==(choice.get('finish_reason')=='length') and r['hit_token_cap']==(r['response'].get('usage',{}).get('completion_tokens',0)>=4096);completed.add(r['index'])
   if r.get('recovered_from_transport_journal'):
    recovered=r['recovered_from_transport_journal'];public['recovered_from_transport_journal']={k:recovered[k] for k in ('outcome',) if k in recovered}
    if 'reason' in recovered:public['recovered_from_transport_journal'].update(reason=text_error(recovered['reason']),original_reason_sha256=hashjson(recovered['reason']))
   exported.append(public);latest[r['index']]=r
  summary=totals(exported);summary.update(provider_mode=provider,full198_accuracy_complete_verified=False,archives_pristine_cleanup_complete=False,all_attempts_accounted_for=False,runtime_contract=contract_public,session_collection_audits=[])
  audit_path=directory/'independent-accounting.json'
  try:
   audit=obj(audit_path,provider+'_independent_accounting')
   if not (audit.get('full198_accuracy_complete_verified') is True and audit.get('all_attempts_accounted_for') is True and not audit['record_errors']):raise KeyError('full198 proof pending')
   assert audit['protocol_sha256']==GPQA_PROTOCOL and audit['canonical_driver_sha256']==GPQA_DRIVER and len(completed)==198
   for k,v in summary.items():
    if k in ('expected','completed_nonerror_questions','correct','invalid','truncated','hit_token_cap','error_attempts','attempt_records','accuracy','recovered_records','prompt_tokens','completion_tokens','reasoning_tokens'):assert audit[k]==v,k
   for public_key,private_key in [('all_attempt_prompt_tokens','all_attempt_prompt_tokens'),('all_attempt_completion_tokens','all_attempt_completion_tokens'),('all_attempt_reasoning_tokens','all_attempt_reasoning_tokens')]:assert summary[public_key]==audit[private_key]
   manifest=obj(directory/'manifest.json',provider+'_evaluation_manifest');contract=manifest['runtime']['runtime_contract'];assert contract==live_contract and manifest['selected_indices']==list(range(198)) and manifest['protocol']==frozen
   assert manifest['runtime']['provider_mode']==provider and manifest['runtime']['VLLM_DISABLED_KERNELS']==('RocmGfx1151SkinnyFp8BlockScaledMMKernel' if provider=='baseline' else '')
   assert manifest['base_url']=='http://'+live_contract['pair'][0]+':8000' and manifest['model']=='dsv4-flash' and manifest['prompt_fingerprint']==sha(json.dumps(questions,sort_keys=True).encode())
   attestations={sha(read(p,provider+'_attestation_'+str(i))):p for i,p in enumerate(sorted(sessions.glob('*/startup-attestation.json')))};assert set(audit['actual_session_attestation_hashes']).issubset(attestations)
   assert audit['actual_session_attestation_hashes'],'No actual session attestation'
   for digest,path in attestations.items():
    if digest not in audit['actual_session_attestation_hashes']:continue
    attestation=json.loads(cache[path.resolve()]);base=live_contract['package_root']+'/vllm/'
    for role in ('head','worker'):
     identity=attestation['identity'][role];arm=attestation['workers'][role]['arm']
     assert identity['image_id']==live_contract['image_ids'][role]
     assert identity['hashes'][base+'_rocm_C.abi3.so']==NATIVE and identity['hashes'][base+'model_executor/kernels/linear/fp8/rocm_gfx1151.py']==PROVIDER
     assert arm['armed'] is True and arm['live_expandable_segments'] is False and arm['pre_logits_sync'] is True
    actual=attestation['identity']['head']['process'];assert actual['environ']['VLLM_DISABLED_KERNELS']==manifest['runtime']['VLLM_DISABLED_KERNELS']
    argv=actual['argv'];assert argv[argv.index('--max-num-seqs')+1]=='8' and json.loads(argv[argv.index('--speculative-config')+1])==engine['speculative_config']
   session_audits=[]
   for i,folder in enumerate(sorted({attestations[h].parent for h in audit['actual_session_attestation_hashes']})):
    ep=folder/'accounting-after.json' if (folder/'accounting-after.json').exists() else folder/'accounting-after-recovery-collection.json';pp=folder/'pristine-after.json' if (folder/'pristine-after.json').exists() else folder/'pristine-after-recovery-collection.json';epoch=obj(ep,provider+'_epoch_'+str(i)+'_accounting');pristine=obj(pp,provider+'_epoch_'+str(i)+'_pristine')
    assert set(pristine)=={'head','worker'} and all(p['pristine'] is True and p['checked']==3971 and not p['mismatches'] for p in pristine.values())
    assert epoch['execution']['api_stopped_and_ray_idle'] is True and epoch['collection']['worker_logs_complete'] is True
    checks={role:archive(info,provider+'_epoch_'+str(i)+'_'+role+'_archive') for role,info in epoch['collection']['roles'].items()};assert set(checks)=={'head','worker'}
    for role,info in epoch['collection']['roles'].items():
     provenance=obj(folder/('worker-log-provenance-'+role+'.json'),provider+'_epoch_'+str(i)+'_'+role+'_worker_provenance');assert len(provenance['files'])==3
     with tarfile.open(info['archive'],'r:gz') as raw_archive:
      names={n.removeprefix('./') for n in raw_archive.getnames()};assert all(n.lstrip('/') in names for n in provenance['files'])
      root=epoch['execution'].get('evidence_root')
      if root is None:root=str(Path(obj(folder/'adoption.json',provider+'_epoch_'+str(i)+'_adoption')['server_log']).parent)
      assert root.lstrip('/')+'/memory-rank'+str(0 if role=='head' else 1)+'-100ms.jsonl' in names
    session_audits.append({'session_alias':'session_'+str(i+1),'archives':{'role_'+str(j+1):checks[role] for j,role in enumerate(('head','worker'))},'pristine_files_per_role':3971,'api_stopped_and_ray_idle':True,'worker_logs_complete':epoch['collection']['worker_logs_complete'],'current_worker_fatal_markers_clear':epoch['collection']['current_worker_fatal_markers_clear'],'runtime_stability_clean':epoch.get('runtime_stability_clean',False)})
   assert session_audits
   summary.update(full198_accuracy_complete_verified=True,archives_pristine_cleanup_complete=True,all_attempts_accounted_for=True,session_collection_audits=session_audits)
   for k in ('runtime_stability_clean','clean_single_session_transport','measured_attempt_wall_seconds','attempts_with_unknown_duration','uncommitted_transport_outcomes'):summary[k]=audit.get(k)
   contracts[provider]=contract
  except (FileNotFoundError,KeyError) as error:
   missing.append(provider+'_complete_audit_archive_pristine_cleanup');summary['pending_proofs']=True
  journal=lines(read(directory/'transport.jsonl',provider+'_transport')) if (directory/'transport.jsonl').exists() else []
  observed_attestations={e.get('attestation_sha256') for e in journal if e['event']=='START'}
  setup=[]
  for i,folder in enumerate(sorted(sessions.glob('*'))):
   if not folder.is_dir():continue
   att=folder/'startup-attestation.json'
   linked=att.exists() and sha(att.read_bytes()) in observed_attestations
   if linked:continue
   entry={'session_alias':'nonquestion_session_'+str(i+1),'canonical_transport_starts_associated':0,'api_adoption_present':(folder/'adoption.json').exists()}
   execution=folder/'execution.json'
   if execution.exists():
    value=obj(execution,provider+'_nonquestion_'+str(i+1)+'_execution');entry.update(error=text_error(value.get('error')),cleanup_error=text_error(value.get('cleanup_error')),api_stopped_and_ray_idle=value.get('api_stopped_and_ray_idle'))
   for j,path in enumerate(sorted(folder.glob('*'))):
    if path.is_file():read(path,provider+'_nonquestion_'+str(i+1)+'_source_'+str(j+1))
   setup.append(entry)
  summary['nonquestion_sessions']=setup
  journal_public=[]
  for event in journal:
   e={k:event[k] for k in ('event','index','canonical_attempt','utc_unix','seconds','attestation_sha256','error_type') if k in event}
   if 'request' in event:e['private_request_payload_sha256']=hashjson(event['request'])
   if 'response' in event:e['response']=response_projection(event['response'])
   if 'error' in event:e['error']=text_error(event['error']);e['original_error_sha256']=hashjson(event['error'])
   e['transport_observation_alias']=str(event['index'])+':'+str(event['canonical_attempt']);journal_public.append(e)
  put('results/'+provider+'/responses.jsonl',jsonlines(exported));put('results/'+provider+'/transport.public.jsonl',jsonlines(journal_public));put('results/'+provider+'/audit.public.json',enc(summary));summaries[provider]=summary
 complete=all(s['full198_accuracy_complete_verified'] and s['archives_pristine_cleanup_complete'] for s in summaries.values())
 if complete:assert contracts['baseline']==contracts['skinny']
 if args.mode=='final':assert complete,'Both actual full198 audits, raw archives, pristine checks and cleanup are required'
 status={'status':'FINAL_GPQA_RESULTS_AUDITED' if args.mode=='final' else 'INCOMPLETE_LOCAL_STAGING_NOT_FINAL_RESULTS','both_full198_proofs_complete':complete,'missing_proofs':missing,'no_automatic_accuracy_threshold_or_acceptance':True,'host_API_GPU_network_actions':0};put('STATUS.json',enc(status));put('runtime.public.json',enc(contract_public))
 put('source-provenance.json',enc({'inputs_by_public_alias':inputs,'canonical_driver_sha256':GPQA_DRIVER,'frozen_protocol_sha256':GPQA_PROTOCOL,'grading_function_sha256':sha(function(driver.decode(),'grade').encode()),'study':'same_pair_1Gb_TP2_baseline_and_native_provider','native_kernel_invocation_counts':'NOT_MEASURED','transformations':['Every canonical and recovered/error attempt retained; no fastest or successful-only selection.','Complete model choices/final content/reasoning/output-token fields and usage are unchanged.','Dataset files, input messages/question text, prompt tokens/logprobs, infrastructure/process/container/image IDs and credentials are omitted.','Error infrastructure is redacted; HTTP error bodies that may echo input are represented by byte count and hash.','Raw source/download archives are verified locally and represented by hashes; archives are not redistributed.','GSM attachments and unrelated study networks are not part of this packet.']}))
 table='| Provider | Correct /198 | Accuracy | Invalid | Truncated | At cap | Error attempts |\n|---|---:|---:|---:|---:|---:|---:|\n'
 for provider,s in summaries.items():table+='| '+provider+' | '+(str(s['correct']) if s['full198_accuracy_complete_verified'] else 'pending')+' | '+(f"{100*s['accuracy']:.4f}%" if s['full198_accuracy_complete_verified'] else 'pending')+' | '+str(s['invalid'])+' | '+str(s['truncated'])+' | '+str(s['hit_token_cap'])+' | '+str(s['error_attempts'])+' |\n'
 readme='# GPQA Diamond results\n\nPurpose: compare the original provider and selected gfx1151 native provider on the same TP2 study.\n\nTest plan: all198 pinned Diamond questions, fixed order/Random0, temperature0/seed0, cap4096, final-content reference grading and default high thinking. Matched fixed greedyDSpark5, server sequence cap8/client concurrency1,100000 context,.79 utilization, batch9216, fixed FP8 KV, prefix caching disabled, FULL_AND_PIECEWISE captures4,8/breakable1. Provider disablement is the only comparison change.\n\nTest results:\n\n'+table+'\nEnvironment: selected sourcee256e3f0, gfx1151 TP2, same1Gb transport for both providers. Exact source/native/provider/package hashes and settings are in runtime.public.json. Native invocation counts were not measured.\n\nArtifacts: responses and all durable transport outcomes under results/, frozen protocol/prompt identities, projected audits, source-provenance.json, manifest.json and SHA256SUMS. Verify offline with `python3 build_gpqa.py --verify .`.\n\nNotes: all wrong/invalid/capped/recovered/error attempts remain visible. Model-generated text and usage were not silently edited. Input datasets/prompts are not redistributed; independent prompt reconstruction requires the separately obtained pinned dataset. Accuracy completion does not assert uninterrupted runtime stability.\n'
 if args.mode!='final':readme+='\nThis is incomplete local staging. No final accuracy result or acceptance is claimed.\n'
 put('README.md',readme.encode());put('build_gpqa.py',Path(__file__).read_bytes());put('gpqa_public.py',Path(__file__).with_name('gpqa_public.py').read_bytes());scan(files)
 for path,data in cache.items():assert path.read_bytes()==data,'Input changed during snapshot'
 manifest={'schema':'pr63199-gpqa-only-public-v1','mode':args.mode,'outputs':{name:{'bytes':len(data),'sha256':sha(data)} for name,data in sorted(files.items())}};put('manifest.json',enc(manifest));put('SHA256SUMS',''.join(sha(data)+'  '+name+'\n' for name,data in sorted(files.items())).encode());verify_payload(files,emit=False);args.output.mkdir(parents=True)
 for name,data in files.items():p=args.output/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
 verify(args.output)

if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--inputs',type=Path);parser.add_argument('--mode',choices=('staging','final'));parser.add_argument('--output',type=Path);parser.add_argument('--verify',type=Path);args=parser.parse_args()
 try:
  if args.verify:verify(args.verify)
  else:assert args.inputs and args.output and args.mode;build(args)
 except (AssertionError,KeyError,ValueError,OSError) as error:raise SystemExit('REFUSED: '+str(error))
