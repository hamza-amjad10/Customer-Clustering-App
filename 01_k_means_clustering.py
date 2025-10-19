import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import joblib

df=pd.read_csv("Mall_Customers.csv")

# first map the gender column
df["Gender"]=df["Gender"].map({"Male":1,"Female":0})
# lets find how many clusters we need for k means using elbow method

X=df[["Gender","Age","Annual Income (k$)","Spending Score (1-100)"]]
# wcss=[]

# for k in range(1,11):
#     kmeans=KMeans(n_clusters=k,random_state=42)
#     kmeans.fit(X)
#     wcss.append(kmeans.inertia_)
    
    
# plt.plot(range(1,11),wcss,marker="o")
# plt.title("Elbow Method for Optimal k")
# plt.xlabel("Number of Clusters")
# plt.ylabel("WCSS intertia ")
# plt.show()

# so we get the answer n=6 using elbow technique

kmeans=KMeans(n_clusters=6,random_state=42)
df["Cluster"]=kmeans.fit_predict(X)

# print(df.head())

print("silhouette score is: ",silhouette_score(X,df["Cluster"]))
    
# now make scratters of all clusters

# plt.figure(figsize=(7,5))
# plt.title("All clsuters in data points")
# plt.scatter(
#     df["Annual Income (k$)"],
#     df["Spending Score (1-100)"],
#     c=df["Cluster"],
#     cmap="viridis",
#     s=50,
#     label='Customers'
# )

# plt.show()

# def cluster_function(gender,age,annualincome,spendingscore):
#     new_data=np.array([[gender,age,annualincome,spendingscore]])
#     cluster=kmeans.predict(new_data)
#     print(f"This customer belongs to Cluster: {cluster[0]}")

    


# predicted_value=cluster_function(1,25,17,77)
# print(predicted_value)

    
    
joblib.dump(kmeans,"KMeans_Model_train.pkl")