import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

df=pd.read_csv('Crop_recommendation.csv')
print(df.head())
print(df.info())

x=df.drop(columns=['label'])
y=df['label']
scalar=StandardScaler()
x_scaled=scalar.fit_transform(x)
x_scaled_df=pd.DataFrame(x_scaled,columns=x.columns)
x_features=x.columns

pca=PCA(n_components=.95)
x_pca=pca.fit_transform(x_scaled_df)
model=RandomForestClassifier()

x_train,x_test,y_train,y_test=train_test_split(x_pca,y,test_size=0.20)
model.fit(x_train,y_train)
y_pred=model.predict(x_test)
print(f'Components Used:{pca.n_components_}')
print(f'Accuracy:{accuracy_score(y_test,y_pred)}')
accuracy=accuracy_score(y_test,y_pred)

import os,joblib
model_path=os.path.join(os.path.dirname(os.path.abspath(__file__)),'model')
try:
    joblib.dump(scalar,os.path.join(model_path,'scalar.pkl'))
    joblib.dump(model,os.path.join(model_path,'model.pkl'))
    joblib.dump(pca,os.path.join(model_path,'pca.pkl'))
    joblib.dump(x.columns.tolist(),os.path.join(model_path,'features.pkl'))
    joblib.dump(accuracy,os.path.join(model_path,'accuracy.pkl'))
    print('Model saved sucessfully!')



except Exception as e:
    print(f'Error saving model: {e}')
    