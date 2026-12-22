"""k-wise matching from unlabeled 2D point coordinates, with separate reference protocols."""
from pathlib import Path
from hashlib import sha256
import argparse,json,sys
from kwise_zero_view import native, solve as zero_solve

METHOD='KWISE_MGM'
def solve(points):
    sizes=list(map(len,points))
    result=None
    if 0 in sizes:
        nz=[s for s in sizes if s]
        if len(nz)>=3 and min(nz)>=2 and sum(z>min(nz) for z in nz)<=2:
            result=zero_solve(points)
            result.update(status='VALID',partition_legal=True,reference_protocol='empty_projection_equal' if len(set(nz))==1 else 'empty_projection_min_ref')
    if result is None:
        result=native.solve(points)
        result.update(reference_protocol=result.get('solver_branch') or result.get('stop_reason'))
    result.update(method=METHOD,full_observation_sizes=sizes,ground_truth_opened=False)
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,required=True);p.add_argument('--input-sha256',required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,required=True)
    a=p.parse_args();raw=a.input.read_bytes();obs=json.loads(raw)
    if a.seed!=2026112401 or set(obs)!={'points'} or sha256(raw).hexdigest()!=a.input_sha256:
        raise ValueError('Expected the specified seed and exact points-only file')
    if a.output.exists():raise FileExistsError(a.output)
    result=solve(obs['points']);result['input_sha256']=a.input_sha256
    a.output.write_text(json.dumps(result,allow_nan=False,separators=(',',':')),encoding='utf8')
    if result['status']=='VALID':return 0
    if result['status'] in ('NATIVE_UNSUPPORTED','STRUCTURAL_UNSUPPORTED'):return 2
    if result['status']=='BLOCKED_REFERENCE_FORMULATION':return 4
    return 1

if __name__=='__main__':raise SystemExit(main())
