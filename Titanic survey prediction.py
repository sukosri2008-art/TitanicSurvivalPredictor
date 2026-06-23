import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
data = pd.read_csv(r"C:\Users\srija\Downloads\titanic (1).csv")
df=pd.DataFrame(data)
df["Sex"]=df["Sex"].map({"male":0,"female":1})
df["Age"]=df["Age"].fillna(df["Age"].median())
X = df[["Parch" ,"Sex","Age","SibSp","Pclass"]]
y=df["Survived"]
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.3,random_state=42)
model=LogisticRegression(max_iter=200)
model.fit(X_train,y_train)
st.title("TITANIC SURVIVAL PREDICTION")
st.subheader("Finding the survival cases")
Name=st.text_input("Enter Name")
Pclass=st.selectbox("PASSENGER CLASS",[1,2,3])
Sex = st.selectbox("ENTER YOUR GENDER HERE :",["Male","Female"])
Age=st.slider("SELECT AGE:",min_value=1,max_value=100,value=18)
SibSp=st.number_input("SIBLINGS/SPOUSE:",min_value=0,max_value=20)
Parch=st.number_input("Parents/Children:",min_value=0,max_value=20)
Sex = 0 if Sex=="Male" else 1
if st.button("Predict"):
    prediction= model.predict([[Parch,Sex ,Age,SibSp,Pclass]])
    st.write("PREDICTION:",prediction)
    y_pred=model.predict(X_test)
    st.write("REAL VALUE:",y_test)
    accuracy=accuracy_score( y_pred,y_test)
    st.write("ACCURACY:",accuracy*100)
    if(prediction[0] == 1):
        st.success(f"{Name}SURVIVED!!")
    else:
        st.error(f"{Name}  IS DEAD")
 
