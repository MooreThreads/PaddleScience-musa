#!/usr/bin/env python3
"""Fail-closed verifier for the sealed PaddleScience three-repository closure."""
import argparse, hashlib, json, tarfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / 'Docs/Notes/evidence/paddlescience-source-closure.json'
FRONTIER = '0687199e3a858d4363c406281fb9345934ee1a39'
EXPECTED = {
 'paddle-musa': ('/artifacts/paddle-musa-607ef3c0.tar',6318080,'8bc8acf86a1703655fc3e247dc83a9b77919d324ec740b11592d129d73b8b961','607ef3c045a88d0cda868771c91e862c052be0da','45ba2f79fc19c38fb7c439cec7c4afc6712e6215'),
 'paddle': ('/artifacts/paddle-529fbc7139f44da6c0046c5aa99959d1aa43c9d4.tar.gz',18763244,'d3a74947fa9d9d4f50d3019bef99777c08b1661a66e9e1bb659d3f439aa6fdc2','529fbc7139f44da6c0046c5aa99959d1aa43c9d4','df2bb7706b271f360a85cf19e91086abd4059809'),
 'mutlass': ('/artifacts/mutlass-cf3c404a401ef279f36260f3473650312073c3f1.tar',6246400,'463742dc5e6a0c0bcec4ef91598b774005874998faffbb0e7567cba24ec2329c','cf3c404a401ef279f36260f3473650312073c3f1','a7763e357a098f2bfeae3f85b39c68feaa16c97e')}

class ReceiptError(RuntimeError): pass
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def validate(path=RECEIPT):
 try: d=json.loads(Path(path).read_text())
 except Exception as e: raise ReceiptError(f'parse: {e}')
 if d.get('schema')!='paddlescience.source-closure/v2' or d.get('accepted_parent')!=FRONTIER: raise ReceiptError('schema/frontier mismatch')
 if d.get('verdict')!='GO' or d.get('closure_complete') is not True: raise ReceiptError('closure is not complete')
 repos=d.get('repositories');
 if not isinstance(repos,list) or len(repos)!=3: raise ReceiptError('exactly three repositories required')
 by={x.get('name'):x for x in repos}
 if set(by)!=set(EXPECTED): raise ReceiptError('repository omission or substitution')
 for n,(src,size,digest,commit,tree) in EXPECTED.items():
  x=by[n]
  if x.get('artifact',{}).get('source')!=src or x['artifact'].get('size')!=size or x['artifact'].get('sha256')!=digest: raise ReceiptError(f'{n} artifact mismatch')
  if x.get('commit')!=commit or x.get('tree')!=tree or not x.get('canonical_ssh_remote'): raise ReceiptError(f'{n} identity mismatch')
  if x.get('manifest',{}).get('tracked_nodes',0)<=0 or len(x.get('modes',{}))==0 or 'nested_git' not in x or 'license' not in x: raise ReceiptError(f'{n} incomplete manifest evidence')
  p=Path(src)
  if not p.is_file() or p.stat().st_size!=size or sha(p)!=digest: raise ReceiptError(f'{n} reauthentication failed')
 edges=d.get('dependency_edges',[])
 if not any(e.get('path')=='Paddle' and e.get('commit')==EXPECTED['paddle'][3] for e in edges) or not any(e.get('path')=='backends/musa/third_party/mutlass' and e.get('commit')==EXPECTED['mutlass'][3] for e in edges): raise ReceiptError('dependency edge mismatch')
 controls=d.get('controls',{})
 if not all(controls.get(k)=='PASS_FAIL_CLOSED' for k in ('omission','substitution','digest','archive_traversal','false_go')): raise ReceiptError('controls incomplete')
 return d
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--receipt',type=Path,default=RECEIPT); a=ap.parse_args()
 try: d=validate(a.receipt)
 except ReceiptError as e: print('FAIL:',e); return 1
 print('receipt: OK verdict=%s repositories=%d'% (d['verdict'],len(d['repositories']))); return 0
if __name__=='__main__': raise SystemExit(main())
