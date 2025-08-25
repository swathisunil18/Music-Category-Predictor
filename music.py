import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import joblib

mydata = pd.read_csv("music.csv")

ge_le = LabelEncoder()
mydata["Gender_enc"] = ge_le.fit_transform(mydata["Gender"])

gp_le = LabelEncoder()
mydata["Genre_Pref_enc"] = gp_le.fit_transform(mydata["Genre_Pref"])

sc_le = LabelEncoder()
mydata["Song_Category_enc"] = sc_le.fit_transform(mydata["Song_Category"])

x = mydata[["Age", "Gender_enc", "Genre_Pref_enc", "Listening_Hours"]]
y = mydata["Song_Category_enc"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)

model = Sequential()
model.add(Dense(5, activation="relu", input_shape=(4,)))  
model.add(Dense(50, activation="relu"))
model.add(Dense(50, activation="relu"))
model.add(Dense(1))

model.compile(optimizer="adam", loss="mse")
model.fit(x_train, y_train, epochs=100)

y_pred = model.predict(x_test)
r2 = r2_score(y_test, y_pred)
print("R2 Score:", r2)

joblib.dump(model, "music_model.pkl")
print("Model trained and saved as music_model.pkl")
