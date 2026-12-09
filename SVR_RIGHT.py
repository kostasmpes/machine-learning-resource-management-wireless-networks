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
from sklearn import svm

# %%
start = time.time()

# %%
#elenxos tou SVR gia sikgrisi apotelesmaton
svr_rbf=svm.SVR(kernel='rbf').fit(X_train, y_train)

# %%
stop = time.time()

# %%
#ipologismos xronou gia train tou montelou 
print(f"Training time: {stop - start}s")

# %%
#ipologismos rmse gia to euros C gia to train 
from sklearn.metrics import mean_squared_error
rmse_list_c_train = []
c_range = np.arange(0.01,130,10)

for c in c_range:
        svr_rbf = svm.SVR(C = c)
        svr_rbf.fit(X_train, y_train)
        pred_svr_train = svr_rbf.predict(X_train)
        test_rmse = np.sqrt(mean_squared_error(y_train,pred_svr_train))
        rmse_list_c_train.append(test_rmse)

# %%
rmse_list_c_train

# %%
plt.plot(c_range,rmse_list_c_train,color='pink', marker='o',
         markerfacecolor='red',markersize=10,label='Training')
plt.legend()
plt.xlabel('C_range')
plt.ylabel('RMSE_list')
plt.title('C per RMSE')

# %%
#ipologismos rmse gia to euros C gia to valid 
from sklearn.metrics import mean_squared_error
rmse_list_c_valid = []
c_range = np.arange(0.01,130,10)

for c in c_range:
        svr_rbf = svm.SVR(C = c)
        svr_rbf.fit(X_train, y_train)
        pred_svr_valid = svr_rbf.predict(X_valid)
        test_rmse = np.sqrt(mean_squared_error(y_valid,pred_svr_valid))
        rmse_list_c_valid.append(test_rmse)

# %%
rmse_list_c_valid

# %%
plt.plot(c_range,rmse_list_c_valid,color='pink', marker='o',
         markerfacecolor='red',markersize=10,label='Validation')
plt.legend()
plt.xlabel('C_range')
plt.ylabel('RMSE_list')
plt.title('C per RMSE')

# %%
plt.figure(figsize=(10,6))
plt.plot(c_range,rmse_list_c_train,color='pink', marker='o',
         markerfacecolor='red',markersize=10,label='Training')
plt.plot(c_range,rmse_list_c_valid,color='pink',marker='o',
         markerfacecolor='green',markersize=10,label='Validation')
plt.legend()
plt.xlabel('C_range')
plt.ylabel('RMSE_list')
plt.title('C per RMSE')

# %%
#ipologismos rmse gia to euros gamma gia to train 
from sklearn.metrics import mean_squared_error
rmse_list_gamma_train = []
gamma_range =np.arange (10,140,10)

for g in gamma_range:
        svr_rbf = svm.SVR(gamma = g)
        svr_rbf.fit(X_train, y_train)
        pred_svr_train = svr_rbf.predict(X_train)
        test_rmse = np.sqrt(mean_squared_error(y_train,pred_svr_train))
        rmse_list_gamma_train.append(test_rmse)

# %%
rmse_list_gamma_train

# %%
plt.plot(gamma_range,rmse_list_gamma_train,color='pink', marker='o',
         markerfacecolor='black',markersize=10,label='Training')
plt.legend()
plt.xlabel('Gamma_range')
plt.ylabel('RMSE_list')
plt.title('Gamma per RMSE')

# %%
#ipologismos rmse gia to euros gamma gia to valid 
from sklearn.metrics import mean_squared_error
rmse_list_gamma_valid = []
gamma_range =np.arange (10,140,10)

for g in gamma_range:
        svr_rbf = svm.SVR(gamma = g)
        svr_rbf.fit(X_train, y_train)
        pred_svr_valid = svr_rbf.predict(X_valid)
        test_rmse = np.sqrt(mean_squared_error(y_valid,pred_svr_valid))
        rmse_list_gamma_valid.append(test_rmse)

# %%
rmse_list_gamma_valid

# %%
plt.plot(gamma_range,rmse_list_gamma_valid,color='pink', marker='o',
         markerfacecolor='blue',markersize=10,label='Validation')
plt.legend()
plt.xlabel('Gamma_range')
plt.ylabel('RMSE_list')
plt.title('Gamma per RMSE')

# %%
plt.figure(figsize=(10,6))
plt.plot(gamma_range,rmse_list_gamma_train,color='pink', marker='o',
         markerfacecolor='black',markersize=10,label='Training')
plt.plot(gamma_range,rmse_list_gamma_valid,color='pink',marker='o',
         markerfacecolor='blue',markersize=10,label='Validation')
plt.legend()
plt.xlabel('Gamma_range')
plt.ylabel('RMSE_list')
plt.title('Gamma per RMSE')

# %%
rmse_list=[]

C_range = np.arange(0.01,130,10)
Gamma_range=np.arange (10,140,10)

for C in C_range:
    for gamma in Gamma_range:
        svr_rbf = svm.SVR(C=C,gamma=gamma)
        svr_rbf.fit(X_train,y_train)
        
        pred_svr_train = svr_rbf.predict(X_train)
        test_rmse = np.sqrt(mean_squared_error(y_train,pred_svr_train))
        rmse_list.append(test_rmse)

# %%
import numpy as np
import math
import matplotlib.pyplot as plt
import seaborn as sns

C_range = np.arange(0.01,130,10)
Gamma_range=np.arange (10,140,10)

x_list = rmse_list
x = np.array((x_list))
x_res=x.reshape(len(C_range),len(Gamma_range))

# %%
x_res

# %%
plt.figure(figsize=(8, 6))
plt.subplots_adjust(left=0.2, right=0.95, bottom=0.15, top=0.95)
plt.imshow(
    x_res,
    interpolation="nearest",
    cmap=plt.cm.hot,
   # norm=MidpointNormalize(vmin=0.2, midpoint=0.92),
)
plt.xlabel("gamma")
plt.ylabel("C")
plt.colorbar()
plt.xticks(np.arange(len(Gamma_range)), Gamma_range)
plt.yticks(np.arange(len(C_range)), C_range)
plt.title("Train-RMSE")
plt.show()

# %%
rmse_list_1=[]

C_range = np.arange(0.01,130,10)
Gamma_range=np.arange (10,140,10)

for C in C_range:
    for gamma in Gamma_range:
        svr_rbf = svm.SVR(C=C,gamma=gamma)
        svr_rbf.fit(X_train,y_train)
        
        pred_svr_valid = svr_rbf.predict(X_valid)
        test_rmse = np.sqrt(mean_squared_error(y_valid,pred_svr_valid))
        rmse_list_1.append(test_rmse)

# %%
import numpy as np
import math
import matplotlib.pyplot as plt
import seaborn as sns

C_range = np.arange(0.01,130,10)
Gamma_range=np.arange (10,140,10)

x_list_1 = rmse_list_1
x_1 = np.array((x_list_1))
x_res_1=x_1.reshape(len(C_range),len(Gamma_range))

# %%
x_res_1

# %%
plt.figure(figsize=(8, 6))
plt.subplots_adjust(left=0.2, right=0.95, bottom=0.15, top=0.95)
plt.imshow(
    x_res_1,
    interpolation="nearest",
    cmap=plt.cm.hot,
   # norm=MidpointNormalize(vmin=0.2, midpoint=0.92),
)
plt.xlabel("gamma")
plt.ylabel("C")
plt.colorbar()
plt.xticks(np.arange(len(Gamma_range)), Gamma_range)
plt.yticks(np.arange(len(C_range)), C_range)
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
svr_rbf=svm.SVR(kernel='rbf',gamma=130, C=0.01).fit(X_train, y_train)

# %%
X_test,y_test=(scaled_df_limaniou,df_limaniou['RSSNR'])

# %%
pred_limaniou = svr_rbf.predict(X_test)

# %%
#exagoume apotelesmata gia to neo montelo (test)
from sklearn.metrics import mean_absolute_error
print("Mean Squared Error = ", mean_squared_error(y_test, pred_limaniou))
print("Root Mean Squared Error = ", np.sqrt(mean_squared_error(y_test, pred_limaniou)))
print("Mean Absolute Error = ",mean_absolute_error(y_test, pred_limaniou))
