"""Independent implementation of Zhu et al. Algorithm 1 on unlabeled 2D point coordinates."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from threadpoolctl import threadpool_limits

from nmgm_solver import build_evidence, full_flow


CONFIG = dict(continuous_max_iter=1000, continuous_relative_tolerance=1e-6,
              division_floor=1e-15, alpha0=1.0, alpha_step=0.9, objective='normalized',
              max_outer_rounds=100, max_inner_passes=100, case_seconds=float('inf'),
              maxima_rule='mutual', singleton_soft='rowmax', accept_tolerance=0.0,
              merge_rule='paper_no_objective_gate')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    start=time.perf_counter()
    raw=args.input.read_bytes()
    doc=json.loads(raw)
    if set(doc)!={'points'}:
        raise ValueError('Expected unlabeled 2D point coordinates only')
    with threadpool_limits(limits=1):
        evidence,frontend=build_evidence(doc['points'])
        groups,details=full_flow(evidence,CONFIG)
    events=[e for e in details['events'] if e['kind']=='block']
    diagnostics={k: details[k] for k in ('status','order','alpha_final') if k in details}
    diagnostics.update(block_steps=len(events),merge_steps=sum(e['kind']=='merge' for e in details['events']),
                       eq20_iteration_limit=sum(e['continuous']['status']=='ITERATION_LIMIT' for e in events),
                       numerical_failures=sum(e['continuous']['status']=='NUMERICAL_FAILURE' for e in events),
                       objective_history=details['history'],frontend=frontend,
                       eq20_block_stop_evidence=[
                           dict(outer=e.get('outer'), pass_index=e.get('pass_index'), view=e['view'],
                                status=e['continuous']['status'], iterations=e['continuous'].get('iterations'),
                                relative_change=e['continuous'].get('relative_change'),
                                orthogonality_error=e['continuous'].get('orthogonality_error'))
                           for e in events
                       ])
    complete=(details['status']=='NO_FEASIBLE_MERGE' and not diagnostics['numerical_failures'])
    result=dict(status='VALID' if complete else 'RESOURCE_OR_NUMERICAL_LIMIT',
                method='NMGM', config='NMGM_COORDINATES',
                input_sha256=hashlib.sha256(raw).hexdigest(),groups=groups,sizes=evidence.sizes,
                diag=diagnostics,elapsed_s=time.perf_counter()-start)
    args.output.write_text(json.dumps(result,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    main()
