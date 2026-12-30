import pandas as pd
import numpy as np
import json

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from xgboost import XGBRegressor

ROOT='/run/media/Mody_2004/The Fool/University/Semester 6/Research'
ORIGINAL=f'{ROOT}/Original Dataset/Export_complet_toutes_versions.csv'

# 1. Parse original EDF export using its real semicolon/CP1252 format.
edf=pd.read_csv(ORIGINAL, sep=';', encoding='cp1252', skiprows=1, low_memory=False)
edf['start']=pd.to_datetime(edf['Date de début'], errors='coerce')
edf['end']=pd.to_datetime(edf['Date de fin'], errors='coerce')
edf['publication']=pd.to_datetime(edf['Date de publication'], errors='coerce')

# 2. Nuclear 2023 candidate population and latest-identifiant audit.
nuclear=edf[edf['Filière'].eq('Nucléaire')].copy()
start2023=nuclear[nuclear['start'].dt.year.eq(2023)].copy()
latest=start2023.sort_values(['Identifiant','Numéro de version','publication']).groupby('Identifiant',as_index=False).tail(1).copy()
latest['Name']=latest['Nom'].astype(str).str.strip().str.upper()

# 3. Build monthly union intervals from latest event rows.
segments=[]
for _,row in latest.iterrows():
    current=row['start']; end=row['end']
    if pd.isna(current) or pd.isna(end) or end<=current:
        continue
    while current<end:
        month_end=current.to_period('M').to_timestamp(how='end')
        seg_end=min(end,month_end)
        if seg_end>current:
            segments.append({'Identifiant':row['Identifiant'],'Name':row['Name'],'Status':row['Status'],
                             'Month':current.month,'start':current,'end':seg_end})
        current=month_end+pd.Timedelta(seconds=1)

seg=pd.DataFrame(segments)
monthly_rows=[]
for (name,month),g in seg.groupby(['Name','Month']):
    intervals=sorted(zip(g['start'],g['end']))
    merged=[]
    for start,end in intervals:
        if not merged or start>merged[-1][1]:
            merged.append([start,end])
        else:
            merged[-1][1]=max(merged[-1][1],end)
    duration=sum((end-start).total_seconds()/3600 for start,end in merged)
    dates=set()
    for start,end in merged:
        cur=start.normalize()
        while cur<=end:
            dates.add(cur.date())
            cur+=pd.Timedelta(days=1)
    monthly_rows.append({'Name':name,'Month':month,'outage_duration':duration,
                         'outage_days':len(dates),'has_outage':int(duration>0)})
original_monthly=pd.DataFrame(monthly_rows)

# 4. Fuse with surviving nearest-plant VIIRS join.
join=pd.read_csv(f'{ROOT}/power_2023_with_viirs (1).csv')
join['Name']=join['Name'].astype(str).str.replace('"','',regex=False).str.strip().str.upper()
join['Month']=join['source_file'].str.extract(r'france(\d+)\.csv',expand=False).astype(float)
join=join[join['light_intensity'].notna() & join['Month'].notna()].copy()
join['radiance']=pd.to_numeric(join['light_intensity'],errors='coerce')
join=join[join['radiance'].notna()].copy()
join['Month']=join['Month'].astype(int)

radiance=join.groupby(['Name','Month'],as_index=False).agg(
    radiance_mean=('radiance','mean'),radiance_var=('radiance','var'),
    radiance_min=('radiance','min'),radiance_max=('radiance','max'),
    radiance_std=('radiance','std'),distance_km=('distance_km','median'),
    Latitude=('Latitude','first'),Longitude=('Longitude','first'))
groups=join.groupby(['Name','Month'])['radiance']
radiance['radiance_skew']=groups.skew().reset_index(drop=True)
radiance['radiance_kurt']=groups.apply(lambda s:s.kurtosis()).reset_index(drop=True)
radiance=radiance.fillna(0)

fused=radiance.merge(original_monthly,on=['Name','Month'],how='left')
fused[['outage_duration','outage_days','has_outage']]=fused[['outage_duration','outage_days','has_outage']].fillna(0)
fused['coastal_indicator']=((fused['Longitude']<-1.3)|(fused['Longitude']>1.2)&(fused['Latitude']<45)).astype(int)
fused['seasonal_flag']=fused['Month'].isin([12,1,2]).astype(int)
month_dummies=pd.get_dummies(fused['Month'],prefix='month',dtype=int)
fused=pd.concat([fused,month_dummies],axis=1)

for c in ['radiance_mean','radiance_var','radiance_std','radiance_min','radiance_max','radiance_skew','radiance_kurt']:
    fused[f'{c}_log1p']=np.log1p(fused[c].clip(lower=1e-6))

# 5. Paper-style features and temporal holdout.
feature_cols=['radiance_mean','radiance_var','radiance_std','radiance_min','radiance_max','radiance_skew','radiance_kurt',
              'radiance_mean_log1p','radiance_var_log1p','radiance_std_log1p','radiance_min_log1p','radiance_max_log1p','radiance_skew_log1p','radiance_kurt_log1p',
              'distance_km','Latitude','Longitude','coastal_indicator','seasonal_flag']+[c for c in month_dummies.columns]
train=fused[fused['Month']<=9].copy(); test=fused[fused['Month']>=10].copy()
X_train,y_train=train[feature_cols].fillna(0),train['outage_duration']
X_test,y_test=test[feature_cols].fillna(0),test['outage_duration']

models={
    'Random Forest':RandomForestRegressor(n_estimators=500,max_depth=20,max_features='sqrt',random_state=42,n_jobs=-1),
    'k-NN':Pipeline([('scale',StandardScaler()),('model',KNeighborsRegressor(n_neighbors=15,metric='euclidean'))]),
    'XGBoost':XGBRegressor(n_estimators=1000,max_depth=10,learning_rate=.05,subsample=.8,colsample_bytree=.8,objective='reg:squarederror',random_state=42)
}
metrics=[]
for name,est in models.items():
    est.fit(X_train,y_train); pred=est.predict(X_test)
    metrics.append({'Model':name,'RMSE':float(np.sqrt(mean_squared_error(y_test,pred))),
                    'MAE':float(mean_absolute_error(y_test,pred)),'R2':float(r2_score(y_test,pred))})
metrics_df=pd.DataFrame(metrics)

# 6. Forward-chaining five-fold cross-validation on the paper's training range.
cv_rows=[]
fold=TimeSeriesSplit(n_splits=5)
for name,est in models.items():
    fold_scores=[]
    for tr,va in fold.split(X_train):
        est.fit(X_train.iloc[tr],y_train.iloc[tr]); pred=est.predict(X_train.iloc[va])
        fold_scores.append({'RMSE':float(np.sqrt(mean_squared_error(y_train.iloc[va],pred))),
                            'MAE':float(mean_absolute_error(y_train.iloc[va],pred)),
                            'R2':float(r2_score(y_train.iloc[va],pred))})
    cv_rows.append({'Model':name,
                    'CV_RMSE_mean':np.mean([x['RMSE'] for x in fold_scores]),
                    'CV_MAE_mean':np.mean([x['MAE'] for x in fold_scores]),
                    'CV_R2_mean':np.mean([x['R2'] for x in fold_scores])})
cv_df=pd.DataFrame(cv_rows)

# 7. PCA/k-means clustering audit.
cluster_cols=[c for c in feature_cols if c in fused.columns]
scaled=StandardScaler().fit_transform(fused[cluster_cols].fillna(0))
pca=PCA(n_components=10,random_state=42); components=pca.fit_transform(scaled)
cluster_rows=[]
for k in range(3,8):
    labels=KMeans(n_clusters=k,random_state=42,n_init=20).fit_predict(components)
    cluster_rows.append({'k':k,'silhouette':float(silhouette_score(components,labels)),
                         'davies_bouldin':float(davies_bouldin_score(components,labels))})
cluster_df=pd.DataFrame(cluster_rows)

# 8. Save reproducible outputs.
fused.to_csv(f'{ROOT}/original_dataset_paper_fused_monthly.csv',index=False)
latest.to_csv(f'{ROOT}/original_dataset_2023_latest_events.csv',index=False)
original_monthly.to_csv(f'{ROOT}/original_dataset_monthly_outages.csv',index=False)
metrics_df.to_csv(f'{ROOT}/original_dataset_paper_model_metrics.csv',index=False)
cv_df.to_csv(f'{ROOT}/original_dataset_paper_cv_metrics.csv',index=False)
cluster_df.to_csv(f'{ROOT}/original_dataset_paper_clustering_metrics.csv',index=False)

summary={
 'original_rows':int(len(edf)),
 'nuclear_2023_start_rows':int(len(start2023)),
 'nuclear_2023_unique_identifiants':int(start2023['Identifiant'].nunique()),
 'latest_event_rows':int(len(latest)),
 'latest_unique_names':int(latest['Name'].nunique()),
 'latest_unique_name_start_end':int(latest.groupby(['Name','start','end']).ngroups),
 'paper_claimed_events':4414,
 'existing_join_unique_outage_rows':4423,
 'fused_monthly_rows':int(len(fused)),
 'training_rows':int(len(train)),
 'available_test_rows':int(len(test)),
 'available_test_months':sorted(test['Month'].unique().tolist()),
 'feature_count':len(feature_cols),
 'pca_explained_variance':float(pca.explained_variance_ratio_.sum()),
 'holdout_metrics':metrics,
 'cross_validation':cv_rows,
 'clustering':cluster_rows
}
with open(f'{ROOT}/original_dataset_paper_summary.json','w') as f: json.dump(summary,f,indent=2)
print(json.dumps(summary,indent=2))
