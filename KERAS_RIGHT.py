# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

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
#kanonikopoiisi ton xaraktiristikon 
from sklearn import preprocessing
d = preprocessing.normalize(df1)
scaled_df = pd.DataFrame(d,columns=df1.columns)
scaled_df.head()

# %%
x = scaled_df.values
y = df['RSSNR'].values

# %%
train_size=0.7

# %%
# kanoume train =70% kai test =30% pou antistixei sto rem
from sklearn.model_selection import train_test_split
X_train,X_valid,y_train,y_valid=train_test_split(x,y,train_size=0.7,shuffle=False,random_state=0)

# %%
print(X_train.shape),print(y_train.shape)
print(X_valid.shape),print(y_valid.shape)

# %%
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import keras
from keras.models import Sequential
from keras.layers import Dense

# %%
#dimiourgia tou montelou keras
from tensorflow.keras import models
neural_regressor = models.Sequential(
    [
        keras.layers.Dense(9, activation="relu", input_shape=(X_train.shape[1],)),
        keras.layers.Dense(67, activation="relu"),
        keras.layers.Dense(1)
    ]
)

# %%
neural_regressor.compile(loss= "mean_squared_error" , optimizer="adam", metrics=["mean_squared_error"])

# %%
import time
start = time.time()

# %%
history = neural_regressor.fit(X_train, y_train,epochs=1000,validation_data=(X_valid, y_valid))

# %%
stop = time.time()

# %%
#ipologismos xronou gia train tou montelou 
print(f"Training time: {stop - start}s")

# %%
print(history.history.keys())

# %%
training_rmse = history.history['mean_squared_error']

# %%
plt.figure(figsize=(10,6))
plt.plot(training_rmse,color='red',markersize=10,label='Training')
plt.legend()
plt.title('RMSE per Epoch')
plt.xlabel('Epoch values')
plt.ylabel('RMSE values')

# %%
validation_rmse = history.history['val_mean_squared_error']

# %%
plt.figure(figsize=(10,6))
plt.plot(validation_rmse,color='red',markersize=10,label='Training')
plt.legend()
plt.title('RMSE per Epoch')
plt.xlabel('Epoch values')
plt.ylabel('RMSE values')

# %%
plt.figure(figsize=(10,6))
plt.plot(training_rmse,color='red',markersize=10,label='Training')
plt.plot(validation_rmse,color='blue',markersize=10,label='Validation')
plt.legend()
plt.title('RMSE per Epoch')
plt.xlabel('Epoch values')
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
X_test,y_test=(scaled_df_limaniou,df_limaniou['RSSNR'])

# %%
#exagoume apotelesmata gia to neo montelo (test)
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error

predictions = neural_regressor.predict(X_test)

print("Mean Squared Error : {}".format(mean_squared_error(y_test, predictions)))
print("Root Mean Squared Error : {}".format(np.sqrt(mean_squared_error(y_test, predictions))))
print("Mean Absolute Error : {}".format(mean_absolute_error(y_test, predictions)))
