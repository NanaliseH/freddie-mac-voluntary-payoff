"""Check whether the monthly refinance-incentive association changes by loan age."""
from __future__ import annotations
import importlib.util
import math
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

PROJECT=Path(__file__).resolve().parent
OUTPUT=PROJECT/'Sample Data'/'analysis_outputs'
MAIN_RESULT=OUTPUT/'2015_2020_time_varying_refinance_incentive_model_full_cohort.csv'
RESULT=OUTPUT/'2015_2020_time_varying_refinance_incentive_age_band_sensitivity.csv'
MODEL_PATH=PROJECT/'20_full_cohort_time_varying_refinance_incentive.py'
PERIODS=[(0,12,'Months 1-12'),(12,24,'Months 13-24'),(24,36,'Months 25-36'),(36,60,'Months 37-60')]
spec=importlib.util.spec_from_file_location('full_cohort_cox',MODEL_PATH)
m=importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(m)

NBASE=len(m.BASE_NAMES)
LABELS=m.BASE_NAMES+[f'RefiIncentive_{label.replace(" ", "_")}' for _,_,label in PERIODS]

def expanded_design(x_map,vi,month,n):
    x=np.zeros((n,len(LABELS)),dtype=np.float64)
    x[:,:NBASE]=np.asarray(x_map[vi,month,:n,:NBASE],dtype=np.float64)
    incentive=np.asarray(x_map[vi,month,:n,NBASE],dtype=np.float64)
    for j,(lo,hi,_) in enumerate(PERIODS):
        if lo<=month<hi:
            x[:,NBASE+j]=incentive
            break
    return x

def period_mean_std(x_map,counts,vintages):
    sums=np.zeros(len(LABELS),dtype=np.float64)
    sums2=np.zeros(len(LABELS),dtype=np.float64)
    total=0
    for vi,_ in enumerate(vintages):
        for month in range(m.HORIZON):
            n=int(counts[vi,month])
            if not n: continue
            x=expanded_design(x_map,vi,month,n)
            sums+=x.sum(axis=0)
            sums2+=np.square(x).sum(axis=0)
            total+=n
    means=sums/total
    scales=np.sqrt(np.maximum(sums2/total-means**2,0))
    scales[scales==0]=1.0
    return means,scales,total

def varying_factory(x_map,e_map,counts,vintages):
    def factory(center,scale):
        for vi,_ in enumerate(vintages):
            for month in range(m.HORIZON):
                n=int(counts[vi,month])
                if not n: continue
                x=expanded_design(x_map,vi,month,n)
                event=np.asarray(e_map[vi,month,:n],dtype=bool)
                yield ((x-center)/scale,event)
    return factory

def main():
    if RESULT.exists(): raise FileExistsError(f'Refusing to overwrite {RESULT}')
    for path in [MAIN_RESULT,m.COHORT_PATH,m.PMMS_PATH]:
        if not path.exists(): raise FileNotFoundError(path)
    data,excluded=m.numeric_cohort()
    market=m.load_market()
    with tempfile.TemporaryDirectory(prefix='_age_band_cox_',dir=OUTPUT) as tmp:
        x_map,e_map,counts,vintages,x_path,e_path=m.prepare_full_design(data,market,tmp)
        nrows=int(counts.sum())
        means0,scales0,n0=m.memmap_mean_std(x_map,counts,vintages,len(m.FULL_NAMES))
        fit0=m.optimize_cox(m.full_group_factory(x_map,e_map,counts,vintages,len(m.FULL_NAMES)),m.FULL_NAMES,means0,scales0,'Constant rate-gap effect')
        means1,scales1,n1=period_mean_std(x_map,counts,vintages)
        if n0!=nrows or n1!=nrows: raise RuntimeError('Loan-month row count mismatch')
        fit1=m.optimize_cox(varying_factory(x_map,e_map,counts,vintages),LABELS,means1,scales1,'Age-period-specific rate-gap effects')
        if fit0['events']!=fit1['events']: raise RuntimeError('Event count mismatch between nested models')
        reference=pd.read_csv(MAIN_RESULT)
        saved=reference.loc[reference['Predictor'].eq('RefiIncentive'),'RefiModelLogLikelihood']
        if len(saved)!=1 or abs(float(saved.iloc[0])-fit0['ll'])>1e-3:
            raise RuntimeError('Refitted constant-effect model does not reproduce the saved full-cohort fit')
        lr=max(0.0,2*(fit1['ll']-fit0['ll']))
        lr_p=float(chi2.sf(lr,df=3))
        rows=[]
        for j,(_,_,label) in enumerate(PERIODS):
            beta=float(fit1['coef'][NBASE+j]); se=float(fit1['se'][NBASE+j]); z=beta/se
            rows.append({'Result':'Period-specific hazard ratio','FollowUpPeriod':label,'Beta':beta,'SE':se,
                         'HazardRatio':math.exp(beta),'HR_CI_Lower':math.exp(beta-1.96*se),
                         'HR_CI_Upper':math.exp(beta+1.96*se),'PValue':float(2*norm.sf(abs(z))),
                         'FullModelLogLikelihood':fit1['ll'],'ConstantEffectLogLikelihood':fit0['ll'],
                         'LRStatistic_3df':np.nan,'LR_PValue':np.nan,'Loans':len(data),
                         'LoanMonthRows':nrows,'VoluntaryPayoffs':fit1['events'],'ExcludedMissingPredictors':excluded})
        rows.append({'Result':'Test of equal effect across follow-up periods','FollowUpPeriod':'All four periods',
                     'Beta':np.nan,'SE':np.nan,'HazardRatio':np.nan,'HR_CI_Lower':np.nan,'HR_CI_Upper':np.nan,
                     'PValue':np.nan,'FullModelLogLikelihood':fit1['ll'],'ConstantEffectLogLikelihood':fit0['ll'],
                     'LRStatistic_3df':lr,'LR_PValue':lr_p,'Loans':len(data),'LoanMonthRows':nrows,
                     'VoluntaryPayoffs':fit1['events'],'ExcludedMissingPredictors':excluded})
        pd.DataFrame(rows).to_csv(RESULT,index=False)
        x_map.flush(); e_map.flush()
        x_map._mmap.close(); e_map._mmap.close()
        print(f'Loans={len(data):,}; loan-month rows={nrows:,}; events={fit1["events"]:,}; excluded={excluded}.')
        for row in rows[:-1]: print(f'{row["FollowUpPeriod"]}: HR={row["HazardRatio"]:.4f} ({row["HR_CI_Lower"]:.4f}, {row["HR_CI_Upper"]:.4f}), p={row["PValue"]:.4g}')
        print(f'LR test varying vs constant effect: {lr:.4f} on 3 df, p={lr_p:.6g}')
        print(f'Saved: {RESULT}')

if __name__=='__main__': main()


