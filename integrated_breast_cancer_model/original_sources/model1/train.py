import pandas as pd,numpy as np,joblib,json,warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import StratifiedKFold,cross_val_predict
from sklearn.ensemble import HistGradientBoostingClassifier,RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score,accuracy_score,balanced_accuracy_score,f1_score
m=pd.read_csv('/mnt/user-data/uploads/brca_metabric_clinical_data.tsv',sep='\t')
m=m[m['Chemotherapy'].notna()&m['Hormone Therapy'].notna()].copy()
m=m[m['Sex']=='Female']
ren={'Age at Diagnosis':'age','Tumor Size':'tumor_size','Tumor Stage':'stage','Neoplasm Histologic Grade':'grade',
'Lymph nodes examined positive':'nodes_positive','ER Status':'er','PR Status':'pr','HER2 Status':'her2',
'Inferred Menopausal State':'menopause','Pam50 + Claudin-low subtype':'subtype','Cancer Type Detailed':'histology',
'Cellularity':'cellularity','Mutation Count':'mutation_count'}
X=m[list(ren)].rename(columns=ren)
num=['age','tumor_size','stage','grade','nodes_positive','mutation_count']
cat=[c for c in X if c not in num]
X[cat]=X[cat].astype(object).where(X[cat].notna(),'Unknown')
Y={'chemotherapy':(m['Chemotherapy']=='YES').astype(int).values,'hormone_therapy':(m['Hormone Therapy']=='YES').astype(int).values}
def pre(scale):
    n=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler() if scale else 'passthrough')
    return ColumnTransformer([('n',n,num),('c',OneHotEncoder(handle_unknown='ignore',min_frequency=5),cat)])
cands={'logreg':lambda:make_pipeline(pre(True),LogisticRegression(C=0.3,max_iter=3000)),
'rf':lambda:make_pipeline(pre(False),RandomForestClassifier(500,min_samples_leaf=5,n_jobs=-1,random_state=0)),
'hgb':lambda:make_pipeline(pre(False),HistGradientBoostingClassifier(max_depth=3,learning_rate=0.04,max_iter=250,l2_regularization=2,random_state=0))}
cv=StratifiedKFold(5,shuffle=True,random_state=42)
rep={};final={}
for t,y in Y.items():
    rep[t]={'n':len(y),'positive_rate':round(float(y.mean()),3),'majority_baseline_acc':round(float(max(y.mean(),1-y.mean())),3),'models':{}}
    best=None
    for k,f in cands.items():
        p=cross_val_predict(f(),X,y,cv=cv,method='predict_proba')[:,1]
        # choose threshold maximizing balanced accuracy on OOF probs
        ths=np.linspace(.1,.9,81);th=ths[np.argmax([balanced_accuracy_score(y,p>=s) for s in ths])]
        r={'auc':round(roc_auc_score(y,p),3),'acc@0.5':round(accuracy_score(y,p>=.5),3),'threshold':round(float(th),2),
           'acc@thr':round(accuracy_score(y,p>=th),3),'bal_acc@thr':round(balanced_accuracy_score(y,p>=th),3),'f1@thr':round(f1_score(y,p>=th),3)}
        rep[t]['models'][k]=r;print(t,k,r)
        if best is None or r['auc']>best[1]: best=(k,r['auc'],th)
    rep[t]['selected']=best[0];rep[t]['threshold']=round(float(best[2]),2)
    mdl=CalibratedClassifierCV(cands[best[0]](),cv=5,method='sigmoid').fit(X,y)
    final[t]={'model':mdl,'threshold':float(best[2]),'name':best[0]}
joblib.dump({'models':final,'features':list(X.columns),'num':num,'cat':cat,
 'levels':{c:sorted(X[c].unique().tolist()) for c in cat},
 'ranges':{c:[float(X[c].min()),float(X[c].max())] for c in num}},'model.joblib')
json.dump(rep,open('metrics.json','w'),indent=1)
X.assign(chemotherapy=Y['chemotherapy'],hormone_therapy=Y['hormone_therapy']).head(5).to_csv('example_patients.csv',index=False)
