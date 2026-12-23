"""Authorized staged pilot, shared conservative RUB accounting; no semantic verification."""
import asyncio,json,os
from pathlib import Path
from types import SimpleNamespace
from versions.v32.challenge.p0 import ROOT,HERE,DEFAULT_RUNTIME,bootstrap,inputs,execute,sha

async def main():
 rt=bootstrap(DEFAULT_RUNTIME)
 from src.request_budget import APICallBudgetError
 from dotenv import dotenv_values
 out=ROOT/'experiments/challenge-v32/authorized-pilot-01';out.mkdir(parents=True,exist_ok=True)
 assert sha(ROOT/'data/challenge-v3.2-dev/manifest.sha256')=='29121e9c53356d4d65496345352af9713605bb922c61b67b3188b16734d4b75a'
 env=dotenv_values(ROOT/'.env');key=os.getenv('ROUTERAI_API_KEY') or env.get('ROUTERAI_API_KEY') or env.get('DECISION_API_KEY')
 if not key:raise ValueError('RouterAI credential unavailable')
 profiles=json.loads((HERE/'profiles.json').read_text());lock=asyncio.Lock();condition=asyncio.Condition(lock)
 ledger={'currency':'RUB','limit':50.,'confirmed_upper_estimate':0.,'uncertain_upper':0.,'reserved':0.,'calls':0,'stop':None}
 def save():rt.write_json(out/'rub-ledger.json',ledger)
 class NoJev(rt.httpx2.AsyncBaseTransport):
  async def handle_async_request(self,request):raise AssertionError('No verifier authorized')
 class Meter(rt.httpx2.AsyncBaseTransport):
  def __init__(self,profile):self.profile=profile;self.delegate=rt.httpx2.AsyncHTTPTransport(retries=0)
  async def aclose(self):await self.delegate.aclose()
  async def handle_async_request(self,request):
   body=await request.aread();p=json.loads(body);price=self.profile['prices_rub_per_token']
   reserve=(2*len(body)+8192)*price['prompt']+p['max_tokens']*price['completion']
   async with condition:
    while ledger['reserved'] and ledger['confirmed_upper_estimate']+ledger['uncertain_upper']+ledger['reserved']+reserve>50:await condition.wait()
    if ledger['confirmed_upper_estimate']+ledger['uncertain_upper']+ledger['reserved']+reserve>50:
     ledger['stop']='Conservative RUB limit';save();raise APICallBudgetError(ledger['stop'])
    ledger['reserved']+=reserve;ledger['calls']+=1;save()
   actual=None
   try:
    reply=await self.delegate.handle_async_request(request);raw=await reply.aread()
    if reply.status_code in (400,401,402,403,404,422,429):actual=0.
    if reply.status_code==200:
     try:
      u=json.loads(raw)['usage'];actual=u['prompt_tokens']*price['prompt']+u['completion_tokens']*price['completion']
      if isinstance(u.get('cost'),(float,int)):actual=max(actual,u['cost'])
     except (ValueError,KeyError,TypeError):pass
    return rt.httpx2.Response(reply.status_code,content=raw,headers=dict(reply.headers),request=request)
   finally:
    async with condition:
     ledger['reserved']-=reserve
     if actual is None:ledger['uncertain_upper']+=reserve
     else:ledger['confirmed_upper_estimate']+=actual
     save();condition.notify_all()
 # Existing P0 includes possible Python repair. This authorization excludes repair:
 # use one extraction/classification attempt; transport retries remain technical only.
 import scripts.run_final_study as orchestration
 original=orchestration.run_trial
 async def single(*args,**kwargs):kwargs['attempts']=1;return await original(*args,**kwargs)
 orchestration.run_trial=single
 rt.write_json(out/'authorization.json',{'scope':'pilot17, then P0 challenge if technical readiness','budget_rub':50,'pipeline_attempts':1,'reason':'User explicitly prohibited repair; no verifier or repair calls.'})
 for sample,models in [('pilot17',['qwen']),('challenge',['deepseek','qwen'])]:
  for name in models:
   args=SimpleNamespace(sample=sample,dataset=ROOT/'data/challenge-v3.2-dev',runtime=DEFAULT_RUNTIME,concurrency=4,resume=False,output=out/sample)
   cases,path=inputs(rt,sample,args.dataset)
   status=await execute(rt,args,profiles[name],cases,path,key,{'luna':Meter(profiles[name]),'jev':NoJev()})
   rt.write_json(out/f'{sample}-{name}-status.json',{'status':status})
   if status!='complete':return
   if sample=='pilot17':
    report=json.loads((out/sample/name/'report.json').read_text())
    ready=(report['groups']['all']['available_candidates']==17 and not report['raw_response_errors'] and not report['http_errors'] and not report['provider_mismatches'] and report['provider_attribution_complete'])
    rt.write_json(out/'technical-gate.json',{'ready':ready,'note':'Observed schema adherence is not proof of effective constrained decoding or exact reasoning budget.'})
    if not ready:return
 from versions.v32.challenge.comparison import compare
 compare(out/'challenge')

if __name__=='__main__':asyncio.run(main())
