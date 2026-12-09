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
scaled_df

# %%
x = scaled_df
y = df['RSSNR']

# %%
train_size=0.7

# %%
# kanoume train =70% kai test =30% pou antistixei sto rem
from sklearn.model_selection import train_test_split
X_train,X_valid,y_train,y_valid=train_test_split(x,y,train_size=0.7,shuffle=False)

# %%
print(X_train.shape),print(y_train.shape)
print(X_valid.shape),print(y_valid.shape)

# %%
from sklearn.ensemble import RandomForestRegressor

# %%
regressor = RandomForestRegressor(random_state=0)

# %%
start = time.time()

# %%
regressor.fit(X_train, y_train)

# %%
stop = time.time()

# %%
#ipologismos xronou gia train tou montelou 
print(f"Training time: {stop - start}s")

# %%
#ipologismos rmse gia to euros C gia to train 
from sklearn.metrics import mean_squared_error
RMSE_list_estimators_train = []
estimator_range = np.arange(10, 210, 10)

for estimator in estimator_range:
        regressor = RandomForestRegressor(n_estimators=estimator,random_state=0)
        regressor.fit(X_train, y_train)
        pred_rf_train = regressor.predict(X_train)
        test_rmse = np.sqrt(mean_squared_error(y_train,pred_rf_train))
        RMSE_list_estimators_train.append(test_rmse)

# %%
len(estimator_range)

# %%
RMSE_list_estimators_train

# %%
plt.plot(estimator_range,RMSE_list_estimators_train,color='blue', marker='o',
         markerfacecolor='red',markersize=10,label='Training')
plt.legend()
plt.xlabel('N_estimators')
plt.ylabel('RMSE_list')
plt.title('N_estimators per RMSE')

# %%
#ipologismos rmse gia to euros C gia to valid 
from sklearn.metrics import mean_squared_error
RMSE_list_estimators_valid = []
estimator_range = np.arange(10, 210, 10)

for estimator in estimator_range:
        regressor = RandomForestRegressor(n_estimators=estimator,random_state=0)
        regressor.fit(X_train, y_train)
        pred_rf_valid = regressor.predict(X_valid)
        test_rmse = np.sqrt(mean_squared_error(y_valid,pred_rf_valid))
        RMSE_list_estimators_valid.append(test_rmse)

# %%
len(estimator_range)

# %%
RMSE_list_estimators_valid

# %%
plt.plot(estimator_range,RMSE_list_estimators_valid,color='blue', marker='o',
         markerfacecolor='red',markersize=10,label='Validation')
plt.legend()
plt.xlabel('N_estimators')
plt.ylabel('RMSE_list')
plt.title('N_estimators per RMSE')

# %%
plt.plot(estimator_range,RMSE_list_estimators_valid,color='blue', marker='o',
         markerfacecolor='yellow',markersize=10,label='Validation')
plt.plot(estimator_range,RMSE_list_estimators_train,color='blue', marker='o',
         markerfacecolor='red',markersize=10,label='Training')
plt.legend()
plt.xlabel('N_estimators')
plt.ylabel('RMSE_list')
plt.title('N_estimators per RMSE')

# %%
#ipologismos rmse gia to euros C gia to train 
from sklearn.metrics import mean_squared_error
RMSE_list_depth_train = []
depth_range = np.arange(1, 21, 1)

for depth in depth_range:
        regressor = RandomForestRegressor(max_depth=depth,random_state=0)
        regressor.fit(X_train, y_train)
        pred_rf = regressor.predict(X_train)
        test_rmse = np.sqrt(mean_squared_error(y_train,pred_rf))
        RMSE_list_depth_train.append(test_rmse)

# %%
len(depth_range)

# %%
RMSE_list_depth_train

# %%
plt.plot(depth_range,RMSE_list_depth_train,color='blue', marker='o',
         markerfacecolor='green',markersize=10,label='Training')
plt.legend()
plt.xlabel('Max_depth')
plt.ylabel('RMSE_list')
plt.title('Depth per RMSE')

# %%
#ipologismos rmse gia to euros C gia to valid 
from sklearn.metrics import mean_squared_error
RMSE_list_depth_valid = []
depth_range = np.arange(1, 21, 1)

for depth in depth_range:
        regressor = RandomForestRegressor(max_depth=depth,random_state=0)
        regressor.fit(X_train, y_train)
        pred_rf = regressor.predict(X_valid)
        test_rmse = np.sqrt(mean_squared_error(y_valid,pred_rf))
        RMSE_list_depth_valid.append(test_rmse)

# %%
RMSE_list_depth_valid

# %%
plt.plot(depth_range,RMSE_list_depth_valid,color='blue', marker='o',
         markerfacecolor='green',markersize=10,label='Training')
plt.legend()
plt.xlabel('Max_depth')
plt.ylabel('RMSE_list')
plt.title('Depth per RMSE')

# %%
plt.plot(depth_range,RMSE_list_depth_valid,color='blue', marker='o',
         markerfacecolor='orange',markersize=10,label='Validation')
plt.plot(depth_range,RMSE_list_depth_train,color='blue', marker='o',
         markerfacecolor='green',markersize=10,label='Training')
plt.legend()
plt.xlabel('Max_depth')
plt.ylabel('RMSE_list')
plt.title('Depth per RMSE')

# %%
rmse_list = []

estimator_range =  np.arange(10, 110, 10)
depth_range = np.arange(1, 10, 1)

for estimator in estimator_range:
    for depth in depth_range:
        regressor = RandomForestRegressor(n_estimators=estimator,max_depth=depth)
        regressor.fit(X_train, y_train)
        
        pred_rf_train = regressor.predict(X_train)
        test_rmse = np.sqrt(mean_squared_error(y_train,pred_rf_train))
        rmse_list.append(test_rmse)

# %%
x_list = rmse_list
x = np.array((x_list))
x_res=x.reshape(len(estimator_range),len(depth_range))

# %%
x_res

# %%
plt.figure(figsize=(8, 6))
plt.subplots_adjust(left=0.2, right=0.95, bottom=0.15, top=0.95)
plt.imshow(
    x_res,
    interpolation="nearest",
    #cmap=plt.cm.hot,
    #norm=MidpointNormalize(vmin=0.2, midpoint=0.92),
)
plt.xlabel("Estimator")
plt.ylabel("Depth")
plt.colorbar()
plt.xticks(np.arange(len(estimator_range)), estimator_range)
plt.yticks(np.arange(len(depth_range)), depth_range)
plt.title("Train RMSE")
plt.show()

# %%
rmse_list_1 = []

estimator_range =  np.arange(10, 210, 10)
depth_range = np.arange(1, 21, 1)

for estimator in estimator_range:
    for depth in depth_range:
        regressor = RandomForestRegressor(n_estimators=estimator,max_depth=depth)
        regressor.fit(X_train, y_train)
        
        pred_rf_valid= regressor.predict(X_valid)
        test_rmse = np.sqrt(mean_squared_error(y_valid,pred_rf_valid))
        rmse_list_1.append(test_rmse)

# %%
x_list_1 = rmse_list_1
x_1 = np.array((x_list_1))
x_res_1=x_1.reshape(len(estimator_range),len(depth_range))

# %%
x_res_1

# %%
plt.figure(figsize=(10, 8))
plt.subplots_adjust(left=0.2, right=0.95, bottom=0.15, top=0.95)
plt.imshow(
    x_res_1,
    interpolation="nearest",
    #cmap=plt.cm.hot,
    #norm=MidpointNormalize(vmin=0.2, midpoint=0.92),
)
plt.xlabel("Estimator")
plt.ylabel("Depth")
plt.colorbar()
plt.xticks(np.arange(len(estimator_range)), estimator_range)
plt.yticks(np.arange(len(depth_range)), depth_range)
plt.title("Valid RMSE")
plt.show()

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
regressor = RandomForestRegressor(random_state=0,n_estimators=140,max_depth=7)
regressor.fit(X_train, y_train)

# %%
X_test,y_test=(scaled_df_limaniou,df_limaniou['RSSNR'])

# %%
predictions = regressor.predict(X_test)

# %%
#exagoume apotelesmata gia to neo montelo (test)
from sklearn.metrics import mean_absolute_error
print("Mean Squared Error = ", mean_squared_error(y_test, predictions))
print("Root Mean Squared Error = ", np.sqrt(mean_squared_error(y_test, predictions)))
print("Mean Absolute Error = ",mean_absolute_error(y_test, predictions))
