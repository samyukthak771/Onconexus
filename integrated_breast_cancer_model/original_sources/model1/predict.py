"""Breast cancer treatment decision-support (RESEARCH PROTOTYPE - not for clinical use).
Usage:  python predict.py patient.json      or    from predict import predict_patient
"""
import joblib,json,sys,os,numpy as np,pandas as pd
_B=joblib.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),'model.joblib'))
FEATURES=_B['features'];NUM=_B['num'];CAT=_B['cat']
LABEL={'chemotherapy':'Chemotherapy','hormone_therapy':'Hormone (endocrine) therapy'}

def _frame(p):
    r={f:p.get(f,np.nan) for f in FEATURES}
    d=pd.DataFrame([r])
    for c in NUM: d[c]=pd.to_numeric(d[c],errors='coerce')
    for c in CAT: d[c]=d[c].where(d[c].notna(),'Unknown').astype(object)
    return d

def _proba(t,d): return float(_B['models'][t]['model'].predict_proba(d)[:,1][0])

def _reasons(t,d,top=4):
    """Occlusion: set one feature to 'unknown' and see how the probability moves."""
    base=_proba(t,d);out=[]
    for f in FEATURES:
        d2=d.copy()
        d2[f]=np.nan if f in NUM else 'Unknown'
        out.append((f,base-_proba(t,d2)))
    out=sorted(out,key=lambda x:-abs(x[1]))[:top]
    return [{'feature':f,'value':None if pd.isna(d[f][0]) else (d[f][0].item() if hasattr(d[f][0],'item') else d[f][0]),
             'effect':'raises' if s>0 else 'lowers','probability_shift':round(s,3)} for f,s in out]

def _eligibility(p):
    """Guideline-style eligibility flags. RULE-BASED, NOT LEARNED from data."""
    e=[];er=str(p.get('er','')).lower();pr=str(p.get('pr','')).lower();h=str(p.get('her2','')).lower()
    hr=er=='positive' or pr=='positive'
    if hr: e.append('Endocrine therapy eligible (ER and/or PR positive)')
    if h=='positive': e.append('HER2-targeted therapy eligible (HER2 positive), e.g. trastuzumab-based; oncologist to confirm')
    if er=='negative' and pr=='negative' and h=='negative': e.append('Triple-negative: chemotherapy generally indicated; consider immunotherapy if PD-L1 positive (PD-L1 not in model inputs)')
    if p.get('pik3ca_mutated') and hr and h=='negative': e.append('PIK3CA-mutated HR+/HER2-: PI3K inhibitor (e.g. alpelisib) may be considered in advanced disease')
    if p.get('brca1_mutated') or p.get('brca2_mutated'): e.append('Germline/somatic BRCA alteration reported: PARP inhibitor may be considered (HER2-negative)')
    return e

def predict_patient(p):
    d=_frame(p);res={}
    for t in LABEL:
        pr=_proba(t,d);th=_B['models'][t]['threshold']
        res[t]={'probability':round(pr,3),'predicted':bool(pr>=th),'decision_threshold':round(th,2),'supporting_factors':_reasons(t,d)}
    pred=[LABEL[t] for t in LABEL if res[t]['predicted']]
    alts=[LABEL[t] for t in LABEL if not res[t]['predicted'] and res[t]['probability']>=0.5*_B['models'][t]['threshold']]
    return {'predicted_treatment_categories':pred or ['Neither chemotherapy nor hormone therapy predicted'],
            'prediction_confidence':{LABEL[t]:res[t]['probability'] for t in LABEL},
            'details':res,'alternative_options_borderline':alts,
            'guideline_eligibility_flags_rule_based':_eligibility(p),
            'disclaimer':'Research prototype trained on historical METABRIC treatment patterns. For oncologist review only; not a substitute for clinical judgement.'}

if __name__=='__main__':
    print(json.dumps(predict_patient(json.load(open(sys.argv[1]))),indent=2,default=str))
