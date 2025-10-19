🧩 Customer Segmentation Dashboard (K-Means Clustering)

This project is a Streamlit-based dashboard for customer segmentation using the K-Means clustering algorithm.
It helps identify different customer groups based on their Age, Gender, Annual Income, and Spending Score from the classic Mall_Customers.csv dataset.

📊 Overview

The model uses K-Means to divide customers into 6 distinct clusters determined via the Elbow Method.
This segmentation helps businesses understand customer behavior and target specific groups effectively.

Silhouette Score: 0.4153

Indicates moderate cluster separation — can be improved with more diverse and larger data.

🚀 Features

📈 Elbow Method Visualization to find the optimal number of clusters

🧮 K-Means clustering on customer features

🧠 Prediction module — input a new customer’s data and see which segment they belong to

🌈 Streamlit Dashboard with sidebar navigation and live visuals

🧰 Technologies Used

Python

Streamlit (for UI)

Scikit-learn (for ML model)

Matplotlib (for visualization)

Pandas / NumPy (for data handling)

🧩 How to Run

Clone the repository

git clone https://github.com/hamza-amjad10/Customer-Clustering-App

Run the Streamlit app

streamlit run app.py

💡 Future Improvements

Add more customer features (e.g., purchase frequency, location, product categories)

Test with a larger dataset for better cluster separation

Integrate real-time data from APIs or databases

Implement advanced clustering (DBSCAN, Hierarchical)


🧠 Author
Hamza Amjad
