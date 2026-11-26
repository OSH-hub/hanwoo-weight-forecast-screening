"""Read-only input leakage/timing audit; writes only aggregate evidence."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from forecast_v2 import load,matrices,CONDITIONS,GAINS
p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
if a.out.exists():raise RuntimeError('Refuse to overwrite audit evidence')
d,dt,age,target,g=load(a.data);alter=d.copy()
for c in d.columns:
    if c.startswith('MM12'):alter[c]=20251231 if c.endswith('YMD') else 99999
checks={c:all(np.array_equal(x,z) for x,z in zip(matrices(d,age,g,c),matrices(alter,age,g,c))) for c in CONDITIONS}
discrepancy=np.abs(d[GAINS].to_numpy(float)-g)
# Half of the supplied 0.01 precision; epsilon prevents binary rounding at 0.005
# (e.g. 0.0050000000000000044) from changing the mathematical threshold.
tolerance=.005+1e-12
result=dict(input_sha256=hashlib.sha256(a.data.read_bytes()).hexdigest(),target_field_mutation_leaves_all_predictor_matrices_unchanged=checks,all_chronological_dates=bool((np.diff(age,axis=1)>0).all()),target_older_than_last_predictor=bool((target>age[:,-1]).all()),gain_comparison_tolerance_kg_day=.005,numerical_roundoff_allowance=1e-12,supplied_gain_comparison={name:dict(matches_within_0_005=int((discrepancy[:,j]<=tolerance).sum()),MAE_kg_per_day=float(discrepancy[:,j].mean()),max_discrepancy=float(discrepancy[:,j].max())) for j,name in enumerate(GAINS)},target_age_group_counts={'under335':int((target<335).sum()),'335to395':int(((target>=335)&(target<=395)).sum()),'over395':int((target>395).sum())},birth_year_counts=d.BRTH_YMD.astype(str).str[:4].value_counts().sort_index().to_dict(),individual_records_exported=False)
a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps({'all_target_field_mutation_checks_pass':all(checks.values()),'animals':len(d)}))
