# %%
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import time

# %%
#diabasma csv 
df=pd.read_csv('KNN_CHECK.csv',delimiter=';')

# %%
#metatropi sintetagmenon re radians gia ton ipologismo apostasis 
df['elat']=np.radians(df['NEW LAT'])
df['elon']=np.radians(df['NEW LON'])
df['slat'] = np.radians(df['LAT BS'])
df['slon'] = np.radians(df['LON BS'])

# %%
#ipologismos apostasis
df['dist'] = 6371.01 * np.arccos(np.sin(df['elat'])*np.sin(df['slat']) +np.cos(df['elat'])*np.cos(df['slat'])*np.cos(df['elon'] - df['slon']))

# %%
df.head()

# %%
#kratao ta features pou mou xreiazontai gia to montelo
df1 = df.drop(['RSSNR', 'elat','elon','slat','slon','NUMBER OF RB'],axis=1)

# %%
df1

# %%
#kanonikopoiisi ton features  
from sklearn import preprocessing
d = preprocessing.normalize(df1)
scaled_df = pd.DataFrame(d,columns=df1.columns)
scaled_df.head()

# %%
x = scaled_df
y = df['RSSNR']

# %%
train_size=0.7

# %%
# kanoume train =70% kai valid =30% 
from sklearn.model_selection import train_test_split
X_train,X_valid,y_train,y_valid=train_test_split(x,y,train_size=0.7,shuffle=False)

# %%
print(X_train.shape),print(y_train.shape)
print(X_valid.shape),print(y_valid.shape)

# %%
start = time.time()

# %%
#kanoume train to montelo 
from sklearn.neighbors import KNeighborsRegressor
knn_model = KNeighborsRegressor().fit(X_train, y_train)

# %%
stop = time.time()

# %%
#ipologismos xronou gia train tou montelou 
print(f"Training time: {stop - start}s")

# %%
from sklearn import neighbors
from sklearn.metrics import mean_squared_error
from math import sqrt
import matplotlib.pyplot as plt
# %matplotlib inline  (Jupyter-only command)

# %%
#ipologizoume tis times RMSE gia to train 
rmse_val_train = []
for K in range(2,501,1):
    
    model = neighbors.KNeighborsRegressor(n_neighbors = K)
    model.fit(X_train, y_train)           
    pred_train=model.predict(X_train)          
    error = sqrt(mean_squared_error(y_train,pred_train))
    rmse_val_train.append(error) 
    print('RMSE value for : ' , K , 'is:', error)
    K = K+1

# %%
rmse_val_valid = []
#ipologizoume tis times RMSE gia to valid
for K in range(2,501,1):
    
    model = neighbors.KNeighborsRegressor(n_neighbors = K)
    model.fit(X_train, y_train)           
    pred_valid=model.predict(X_valid)          
    error = sqrt(mean_squared_error(y_valid,pred_valid))
    rmse_val_valid.append(error) 
    print('RMSE value for : ' , K , 'is:', error)
    K = K+1

# %%
plt.figure(figsize=(10,6))
plt.plot(range(2,501,1),rmse_val_train,color='green',markersize=10,label='Training')
plt.plot(range(2,501,1),rmse_val_valid,color='red',markersize=10,label='Valid')
plt.legend()
plt.title('RMSE values vs K Values')
plt.xlabel('K values')
plt.ylabel('RMSE values')

# %%
#diabasma csv neon metriseon 
df_limaniou=pd.read_csv('dedomena_limaniou.csv',delimiter=';')

# %%
df_limaniou

# %%
#metatropi sintetagmenon re radians gia ton ipologismo apostasis 
df_limaniou['elat']=np.radians(df_limaniou['NEW LAT'])
df_limaniou['elon']=np.radians(df_limaniou['NEW LON'])
df_limaniou['slat'] = np.radians(df_limaniou['LAT BS'])
df_limaniou['slon'] = np.radians(df_limaniou['LON BS'])

# %%
#ipologismos apostasis
df_limaniou['dist'] = 6371.01 * np.arccos(np.sin(df_limaniou['elat'])*np.sin(df_limaniou['slat']) +np.cos(df_limaniou['elat'])*np.cos(df_limaniou['slat'])*np.cos(df_limaniou['elon'] - df_limaniou['slon']))

# %%
df_limaniou

# %%
#kratao ta features pou mou xreiazontai gia to montelo
df1_limaniou = df_limaniou.drop(['RSSNR', 'elat','elon','slat','slon','NUMBER OF RB'],axis=1)

# %%
df1_limaniou

# %%
#kanonikopoiisi ton features
from sklearn import preprocessing
d = preprocessing.normalize(df1_limaniou)
scaled_df_limaniou = pd.DataFrame(d,columns=df1_limaniou.columns)
scaled_df_limaniou.head()

# %%
#knn = KNeighborsRegressor(n_neighbors=3)
model = neighbors.KNeighborsRegressor(n_neighbors = 442)
model.fit(X_train, y_train)           

# %%
#orizoume san test set tis nees metriseis
X_test,y_test=(scaled_df_limaniou,df_limaniou['RSSNR'])

# %%
pred_limaniou=model.predict(X_test)

# %%
#exagoume apotelesmata gia to neo montelo (test)
from sklearn.metrics import mean_absolute_error
print("Mean Squared Error = ", mean_squared_error(y_test, pred_limaniou))
print("Root Mean Squared Error = ", np.sqrt(mean_squared_error(y_test, pred_limaniou)))
print("Mean Absolute Error = ",mean_absolute_error(y_test, pred_limaniou))
