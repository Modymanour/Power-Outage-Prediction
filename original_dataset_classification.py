import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

ROOT='/run/media/Mody_2004/The Fool/University/Semester 6/Research'
f=pd.read_csv(f'{ROOT}/original_dataset_paper_fused_monthly.csv')
exclude={'Name','Month','Latitude','Longitude','outage_duration','outage_days','has_outage'}
feature_cols=[c for c in f.columns if c not in exclude]
train=f[f.Month<=9].copy(); test=f[f.Month>=10].copy()
Xtr=train[feature_cols].fillna(0); ytr=train.has_outage.astype(int)
Xte=test[feature_cols].fillna(0); yte=test.has_outage.astype(int)
models={
 'Random Forest':RandomForestClassifier(n_estimators=500,max_depth=20,max_features='sqrt',class_weight='balanced',random_state=42,n_jobs=-1),
 'k-NN':Pipeline([('scale',StandardScaler()),('model',KNeighborsClassifier(n_neighbors=15,metric='euclidean',weights='distance'))]),
 'XGBoost':XGBClassifier(n_estimators=1000,max_depth=10,learning_rate=.05,subsample=.8,colsample_bytree=.8,eval_metric='logloss',random_state=42)
}
rows=[]
for name,est in models.items():
    est.fit(Xtr,ytr); pred=est.predict(Xte); prob=est.predict_proba(Xte)[:,1]
    rows.append({'Model':name,'Accuracy':accuracy_score(yte,pred),'Balanced Accuracy':balanced_accuracy_score(yte,pred),
                 'Precision':precision_score(yte,pred,zero_division=0),'Recall':recall_score(yte,pred,zero_division=0),
                 'F1':f1_score(yte,pred,zero_division=0),'ROC-AUC':roc_auc_score(yte,prob),'Test Positive Rate':yte.mean()})
pd.DataFrame(rows).to_csv(f'{ROOT}/original_dataset_paper_classification_metrics.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False))
