import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.cluster import KMeans
import joblib


model=joblib.load("KMeans_Model_train.pkl")

page=st.sidebar.radio("Navigate",["Home","Prediction","Visualization"])


if page=="Home":
    st.title("Welcome to Customer Segmentation Dashboard")
    st.subheader("Analyze and visualize customer clusters in real-time")
    
    
    st.write("""
This dashboard allows you to:
- Predict customer categories based on Age, Gender, Income, and Spending Score
- Visualize clusters using K-Means
- Explore the elbow method to determine optimal number of clusters
""")

    st.image("ml_image.png", width=400)  
    df = pd.read_csv("Mall_Customers.csv")
    st.metric("Total Customers", df.shape[0])
    st.metric("Number of Features", df.shape[1])



elif page=="Prediction":
    st.title("Customer Segmentation Dashboard")
    
    user_gender=st.selectbox("Gender",["Male","Female"])
    user_age=st.number_input("Age", min_value=10,max_value=100,value=10)
    user_annual=st.number_input("Annual Income (k$)",min_value=1,max_value=100,value=10)
    user_spending=st.number_input("Spending Score (1-100)", min_value=1,max_value=100,value=12)
    
    
    
    if user_gender=="Male":
     user_gender=1
    else:
     user_gender=0
     
     
     
    if st.button("predict"):
     predicted_value=model.predict([[user_gender,user_age,user_annual,user_spending]])
     pre=predicted_value[0]
     if pre==0:
        pre="Careful Spenders"
     elif pre==1:
        pre="Luxury Shoppers"
     elif pre==2:
        pre="Budget Spenders"
     elif pre==3:
        pre="Average Customers"
     elif pre==4:
        pre="Savers"
     else:
        pre="Young Enthusiasts"
     st.success(f"This customer belongs to this category: {pre}")
    


elif page=="Visualization":
    st.title("Elbow Method & Customer Clusters ")
    
    df=pd.read_csv("Mall_Customers.csv")
    df["Gender"]=df["Gender"].map({"Male":1,"Female":0})
    X=df[["Gender","Age","Annual Income (k$)","Spending Score (1-100)"]]
    
    wcss=[]
    
    for k in range(1,11):
        kmeans=KMeans(n_clusters=k,random_state=42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    fig, ax = plt.subplots() 
    ax.plot(range(1,11), wcss, marker="o")
    ax.set_title("Elbow Method for Optimal Clusters")
    ax.set_xlabel("Number of clusters")
    ax.set_ylabel("WCSS")
    st.pyplot(fig)   # Elbow chart
    kmeans=KMeans(n_clusters=6,random_state=42)
    df["Cluster"]=kmeans.fit_predict(X)
    
    fig2, ax2 = plt.subplots()
    ax2.scatter(df["Annual Income (k$)"], df["Spending Score (1-100)"],
            c=df["Cluster"], cmap="viridis", s=50)
    ax2.set_xlabel("Annual Income (k$)")
    ax2.set_ylabel("Spending Score (1-100)")
    ax2.set_title("Customer Clusters")
    st.pyplot(fig2)


    

    
    
