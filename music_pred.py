import joblib
import numpy as np

model = joblib.load("music_model.pkl")

age = float(input("Enter the Age: "))
gen = float(input("Enter the Gender : "))
gp = float(input("Enter the Genre_Pref : "))     
lh = float(input("Enter the Listening_Hours : "))

res = model.predict(np.array([[age, gen, gp, lh]]))
res = round(float(res[0]))


if res == 0:
    print("Song Category is Chill")
elif res == 1:
    print("Song Category is Focus")
elif res == 2:
    print("Song Category is Party")
elif res == 3:
    print("Song Category is Workout")
