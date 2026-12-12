"""Public-safe GPQA response projection and standalone offline verification."""
import argparse,ast,hashlib,importlib.util,json,re,sys
from pathlib import Path
sys.dont_write_bytecode=True
SOURCE='e256e3f01f458c7d56c486e0d69ed247913e511f'
NATIVE='5cff75e55842b70b945f24f82c06573fca38c4949a47e3ec03729a93e10abf8d'
PROVIDER='2c139199102362d672763321c1b034814d6bc69fad7faec262cc215d0cd3f3d4'
PACKAGE='e9ac53da8c9508d3b5446c9b45c705b8cbf844b9fd37eff02efc1c3071f2eef0'
GPQA_PROTOCOL='d28991ffac47dc2e86f5ead197eacc2a9f56ab92980eacac12cd60e203312fd3'
GPQA_DRIVER='01eb3a0158dfba97186cb51cc856b72e43b09daf6acda18a4e8404cafcb18101'
PRIVATE=[r'\b(?:\d{1,3}\.){3}\d{1,3}\b',r'/(?:home|mnt|opt|tmp|var/tmp|phase2|probe)/[A-Za-z0-9_.-]+',r'local'+'host/',r'\b(?:frame|halo|mint)[-_]?\d+\b',r'\b[A-Za-z0-9_.-]+@[A-Za-z0-9_.-]+\b',r'ken'+'eoneth',r'codex-ssh'+'-askpass']

def sha(b):return hashlib.sha256(b).hexdigest()

def hashjson(x):return sha(json.dumps(x,ensure_ascii=False,separators=(',',':')).encode())

def enc(x):return (json.dumps(x,indent=2,allow_nan=False)+'\n').encode()

def jsonlines(rows):return ''.join(json.dumps(r,ensure_ascii=True,allow_nan=False)+'\n' for r in rows).encode()

def lines(b):return [json.loads(s) for s in b.decode().split('\n') if s]

def text_error(x):
 if x is None:return None
 x=str(x);x=re.sub(r'\bBearer\s+[^\s\"\']+','Bearer ${OMITTED}',x,flags=re.I)
 x=re.sub(r'\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?','${ADDRESS}',x)
 return re.sub(r'/(?:home|mnt|opt|tmp|var/tmp)/[^\s\"\'<>),;\]]+','${PRIVATE_PATH}',x)

def function(source,name):
 tree=ast.parse(source);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
 return ast.get_source_segment(source,node)+'\n'

def module(path,name):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def gpqa_grade(text,answer,pattern):
 m=re.search(pattern,text);got=m.group(1) if m else None
 return dict(extracted_answer=got,correct=got==answer,invalid=got is None)

def response_projection(response):
 # All model-generated choices/reasoning/output-token data and usage retained.
 keep=('object','created','choices','usage')
 out={k:response[k] for k in keep if k in response};out['model']='DeepSeek-V4-Flash-0731'
 for name in ('prompt_token_ids','prompt_text','prompt_logprobs'):
  if response.get(name) is not None:out[name+'_omitted_sha256']=hashjson(response[name])
 return out

def scan(files):
 forbidden={'messages','request','prompt_token_ids','prompt_text','prompt_logprobs','question','container_identity','hostname','addr','image_id','image_tag','api_pid','start_ticks','init_host_pid','ray_address','transport_attempt_id','invocation','base_url','api_key','api_keys','password','authorization','access_token','secret_key'}
 def check(value,path=()):
  if isinstance(value,dict):
   assert not forbidden.intersection(value),'Input or infrastructure field escaped projection'
   for key,item in value.items():check(key,path+('<key>',));check(item,path+(key,))
  elif isinstance(value,list):
   for i,item in enumerate(value):check(item,path+(i,))
  elif isinstance(value,str):
   # Exact generated chemistry context, never a general IPv4/content exemption.
   generated_message=(re.fullmatch(r'results/(?:baseline|skinny)/(?:responses|transport[.]public)[.]jsonl',name) is not None
                      and len(path)==5 and path[:2]==('response','choices') and isinstance(path[2],int)
                      and path[3]=='message' and path[4] in ('content','reasoning','reasoning_content','thinking'))
   chemistry_spans={m.span('dotted') for m in re.finditer(r'\b(?:tri|tetra)cyclo\[(?P<dotted>3[.]3[.]1[.]1)\^\{3,7\}(?:\]decane|\]dec-1\(3\)-ene|[.]0\^\{1,3\}\]decane)\b',value,re.I)} if generated_message else set()
   for match in re.finditer(PRIVATE[0],value):assert match.span() in chemistry_spans,(name,PRIVATE[0],path)
 for name,data in files.items():
  # All other privacy patterns remain unconditional over the original bytes.
  for pattern in PRIVATE[1:]:assert not re.search(pattern,data.decode(),re.I),(name,pattern)
  if name.endswith('.json'):check(json.loads(data))
  elif name.endswith('.jsonl'):
   for row in lines(data):check(row)
  else:assert not re.search(PRIVATE[0],data.decode(),re.I),(name,PRIVATE[0])


def totals(rows):
 latest={r['index']:r for r in rows};terminal=[r for r in latest.values() if not r.get('error')]
 out={'expected':198,'completed_nonerror_questions':len(terminal),'correct':sum(r['correct'] for r in terminal),'invalid':sum(r['invalid'] for r in terminal),'truncated':sum(r['truncated'] for r in terminal),'hit_token_cap':sum(r['hit_token_cap'] for r in terminal),'error_attempts':sum(bool(r.get('error')) for r in rows),'attempt_records':len(rows),'recovered_records':sum(bool(r.get('recovered_from_transport_journal')) for r in rows)}
 out['accuracy']=out['correct']/198 if terminal else None
 for label,selection in (('',terminal),('all_attempt_',rows)):
  for field in ('prompt_tokens','completion_tokens'):
   out[label+field]=sum(r.get('response',{}).get('usage',{}).get(field,0) for r in selection)
  out[label+'reasoning_tokens']=sum(r.get('response',{}).get('usage',{}).get('completion_tokens_details',{}).get('reasoning_tokens',0) for r in selection)
 return out

def verify_payload(files,emit=True):
 manifest=json.loads(files['manifest.json'])
 assert set(files)==set(manifest['outputs'])|{'manifest.json','SHA256SUMS'}
 for name,entry in manifest['outputs'].items():assert sha(files[name])==entry['sha256'] and len(files[name])==entry['bytes'],name
 sums={line.split('  ',1)[1]:line.split('  ',1)[0] for line in files['SHA256SUMS'].decode().splitlines()};assert set(sums)==set(files)-{'SHA256SUMS'}
 for name,digest in sums.items():assert sha(files[name])==digest,name
 scan(files);status=json.loads(files['STATUS.json']);protocol=json.loads(files['protocol/frozen.public.json']);identities={x['index']:x for x in json.loads(files['protocol/prompt-identities.json'])};assert set(identities)==set(range(198))
 ready={}
 for provider in ('baseline','skinny'):
  rows=lines(files['results/'+provider+'/responses.jsonl']);audit=json.loads(files['results/'+provider+'/audit.public.json']);completed=set();counts={};bykey={}
  for r in rows:
   q=identities[r['index']];assert all(r[k]==q[k] for k in ('index','prompt_sha256','permutation','correct_answer'))
   assert r['attempt']==counts.get(r['index'],0)+1;counts[r['index']]=r['attempt'];assert r['index'] not in completed
   assert r['request_parameters']=={'temperature':0,'seed':0,'stream':False,'max_tokens':4096}
   if not r.get('error'):
    choice=r['response']['choices'][0];grade=gpqa_grade(choice['message'].get('content') or '',r['correct_answer'],protocol['answer_pattern'])
    for k,v in grade.items():assert r[k]==v
    assert r['truncated']==(choice.get('finish_reason')=='length');assert r['hit_token_cap']==(r['response'].get('usage',{}).get('completion_tokens',0)>=4096);completed.add(r['index'])
   bykey[(r['index'],r['attempt'])]=r
  for k,v in totals(rows).items():assert audit[k]==v,(provider,k)
  journal=lines(files['results/'+provider+'/transport.public.jsonl']);starts={};endings={}
  for e in journal:
   key=(e['index'],e['canonical_attempt']);assert e['transport_observation_alias']==str(key[0])+':'+str(key[1])
   if e['event']=='START':assert key not in starts;starts[key]=e
   else:assert key not in endings and e['event'] in ('RESPONSE','ERROR');endings[key]=e
  assert set(endings).issubset(starts)
  for key,r in bykey.items():
   assert key in starts and r['private_request_payload_sha256']==starts[key]['private_request_payload_sha256']
   if not r.get('error'):assert endings[key]['event']=='RESPONSE' and endings[key]['response']==r['response']
  ready[provider]=audit['full198_accuracy_complete_verified'] and audit['archives_pristine_cleanup_complete']
  if ready[provider]:
   assert completed==set(range(198)) and set(starts)==set(bykey) and audit['all_attempts_accounted_for'] is True
   assert all(s['api_stopped_and_ray_idle'] is True and s['pristine_files_per_role']==3971 and s['archives'] for s in audit['session_collection_audits'])
 assert status['both_full198_proofs_complete']==all(ready.values())
 if manifest['mode']=='final':assert all(ready.values()) and status['status']=='FINAL_GPQA_RESULTS_AUDITED'
 else:assert status['status']=='INCOMPLETE_LOCAL_STAGING_NOT_FINAL_RESULTS'
 if emit:print(json.dumps({'status':status['status'],'offline_integrity_verified':True,'both_full198_proofs_complete':all(ready.values()),'manifest_sha256':sha(files['manifest.json'])}))
 return status

def verify(root):
 root=Path(root);return verify_payload({str(p.relative_to(root)):p.read_bytes() for p in root.rglob('*') if p.is_file()})

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('packet',type=Path);a=p.parse_args();verify(a.packet)
