import numpy as np
import pandas as pd
from scripts.audit_continuation import expanded_frame, EXP_FEATURES
from scripts.robustness import eligible_cells, masks
from src.preparation import FEATURES

def test_engineering_recomputes_from_masked_inputs_and_preserves_absence():
    row={c:'' for c in EXP_FEATURES}
    row.update(gr_liv_area='1000',total_bsmt_sf='500',overall_qual='6',full_bath='2',half_bath='1',bsmt_full_bath='1',bsmt_half_bath='0',bsmt_qual='NA')
    result=expanded_frame(pd.DataFrame([row]),True)
    assert result.loc[0,'total_area']==1500 and result.loc[0,'bathrooms']==3.5 and result.loc[0,'quality_area']==6000
    assert result.loc[0,'bsmt_qual']=='Absent'
    row['gr_liv_area']=''
    result=expanded_frame(pd.DataFrame([row]),True)
    assert np.isnan(result.loc[0,'total_area']) and np.isnan(result.loc[0,'quality_area'])

def test_masking_preserves_structural_absence_and_zero_area():
    row={c:'1' for c in FEATURES}; row.update(total_bsmt_sf='0',garage_area='0',garage_cars='0',garage_type='NA')
    x=pd.DataFrame([row]); eligible=eligible_cells(x); mask=dict(masks(eligible,1200))[40]
    assert not mask.loc[0,['total_bsmt_sf','garage_area','garage_cars','garage_type']].any()

def test_expanded_inputs_exclude_identifiers_and_transaction_outcomes():
    assert len(EXP_FEATURES)==30 and len(set(EXP_FEATURES))==30
    assert not set(EXP_FEATURES).intersection({'order','pid','saleprice','sale_type','sale_condition','yr_sold','mo_sold'})
