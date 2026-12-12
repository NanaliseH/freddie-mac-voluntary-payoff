"""Validate the age-band refinance-incentive Cox fit against lifelines on the saved sample."""
from __future__ import annotations
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from lifelines import CoxTimeVaryingFitter

PROJECT=Path(__file__).resolve().parent
OUTPUT=PROJECT/'Sample Data'/'analysis_outputs'
RESULT=OUTPUT/'2015_2020_time_varying_refinance_incentive_age_band_sample_validation_reproducible_sample.csv'
PERIODS=[(0,12,'1_12'),(12,24,'13_24'),(24,36,'25_36'),(36,60,'37_60')]
model_path=PROJECT/'20_full_cohort_time_varying_refinance_incentive.py'
spec=importlib.util.spec_from_file_location('full_cohort_cox',model_path)
m=importlib.util.module_from_spec(spec); assert spec and spec.loader; spec.loader.exec_module(m)
source13=PROJECT/'13_time_varying_refinance_incentive.py'
spec13=importlib.util.spec_from_file_location('sample_model',source13)
sm=importlib.util.module_from_spec(spec13); assert spec13 and spec13.loader; spec13.loader.exec_module(sm)

def main():
    if RESULT.exists(): raise FileExistsError(f'Refusing to overwrite {RESULT}')
    cohort,_=m.numeric_cohort()
    sample=sm.draw_sample(cohort)
    market=m.load_market()
    panel=sm.build_month_panel(sample,market)
    needed=['Loan Sequence Number','start','stop','Event','OriginationVintage','LTV10','CreditScore50',
            'Original Interest Rate','Term60','HARP Indicator','Occupancy Status','Loan Purpose','RefiIncentive']
    panel=panel.dropna(subset=needed).copy()
    month=panel['Month'].to_numpy(dtype=int)
    incentive=panel['RefiIncentive'].to_numpy(dtype=np.float64)
    labels=list(m.BASE_NAMES)
    interaction_cols=[]
    for lo,hi,suffix in PERIODS:
        col=f'RefiGap_{suffix}'
        panel[col]=np.where((month>=lo)&(month<hi),incentive,0.0)
        interaction_cols.append(col); labels.append(col)
    x=np.column_stack([m.feature_matrix(panel),*[panel[c].to_numpy(dtype=np.float64) for c in interaction_cols]])
    event=panel['Event'].to_numpy(dtype=bool)
    vintage=panel['OriginationVintage'].to_numpy(dtype=int)
    loan_month=panel['Month'].to_numpy(dtype=int)
    means=x.mean(axis=0); scales=x.std(axis=0); scales[scales==0]=1.0
    def factory(center,scale):
        for v in np.unique(vintage):
            for mo in np.unique(loan_month[vintage==v]):
                mask=(vintage==v)&(loan_month==mo)
                yield ((x[mask]-center)/scale,event[mask])
    custom=m.optimize_cox(factory,labels,means,scales,'Sample age-band custom fit')
    formula=sm.BASE_FORMULA+' + '+' + '.join(interaction_cols)
    fitter=CoxTimeVaryingFitter()
    fit_cols=needed+interaction_cols
    fitter.fit(panel[fit_cols],id_col='Loan Sequence Number',start_col='start',stop_col='stop',
               event_col='Event',strata=['OriginationVintage'],formula=formula,show_progress=False)
    ref=fitter.summary
    rows=[]
    for label,coef,se in zip(custom['labels'],custom['coef'],custom['se']):
        rcoef=float(ref.loc[label,'coef']); rse=float(ref.loc[label,'se(coef)'])
        rows.append({'Predictor':label,'CustomCoef':coef,'LifelinesCoef':rcoef,
                     'AbsoluteCoefDifference':abs(coef-rcoef),'CustomSE':se,'LifelinesSE':rse,
                     'AbsoluteSEDifference':abs(se-rse),'CustomLogLikelihood':custom['ll'],
                     'LifelinesLogLikelihood':fitter.log_likelihood_,
                     'Loans':panel['Loan Sequence Number'].nunique(),'LoanMonthRows':len(panel),
                     'VoluntaryPayoffs':int(panel['Event'].sum())})
    result=pd.DataFrame(rows)
    dc=float(result['AbsoluteCoefDifference'].max())
    ds=float(result['AbsoluteSEDifference'].max())
    dl=abs(custom['ll']-fitter.log_likelihood_)
    print(f'Custom vs lifelines: max coefficient difference={dc:.3g}; max SE difference={ds:.3g}; log-likelihood difference={dl:.3g}.')
    if dc>2e-4 or ds>2e-4 or dl>1e-3:
        raise RuntimeError('Age-band grouped fit did not match lifelines within tolerance.')
    result.to_csv(RESULT,index=False)
    print(f'Validation passed for {len(result)} coefficients and SEs across {panel["Loan Sequence Number"].nunique():,} loans, {len(panel):,} loan-month rows, and {int(panel["Event"].sum()):,} payoff events.')
    print(f'Saved: {RESULT}')
if __name__=='__main__': main()

