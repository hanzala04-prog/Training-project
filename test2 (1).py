# actual_prediction.py
# Fish quality prediction using the real fish_data_10000_rows.csv file
# Uses numpy, pandas, matplotlib
# Uses sklearn: LinearRegression, LogisticRegression, KMeans

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans

# ---------------------------------------------------
# Step 1: Read the CSV file
# ---------------------------------------------------

df = pd.read_csv("fish_data_10000_rows_5_to_100.csv")

print("First 5 rows of the dataset:")
print(df.head())

print("")
print("Total number of rows in dataset:", len(df))

# ---------------------------------------------------
# Step 2: Prepare basic input (X) and output (y) columns
# ---------------------------------------------------

X = df[["feed_type_code", "feeding_amount_grams"]]
y = df["quality_score"]

# ---------------------------------------------------
# Step 3: Linear Regression - predicts the exact quality score number
# ---------------------------------------------------

linear_model = LinearRegression()
linear_model.fit(X, y)

# ---------------------------------------------------
# Step 4: Logistic Regression - predicts Good / Not Good (category)
# For this, we first create a new column: 1 = Good, 0 = Not Good
# Good is decided as quality_score of 75 or above
# ---------------------------------------------------

df["is_good_quality"] = 0
df.loc[df["quality_score"] >= 75, "is_good_quality"] = 1

y_class = df["is_good_quality"]

logistic_model = LogisticRegression()
logistic_model.fit(X, y_class)

# ---------------------------------------------------
# Step 5: Take input from user
# ---------------------------------------------------

print("")
print("Enter feed type: 1 for Pellet Feed, 2 for Natural Feed, 3 for Mixed Feed")
feed_type_code = int(input("Feed type code: "))
feeding_amount_grams = float(input("Feeding amount in grams: "))

# ---------------------------------------------------
# Step 5b: Basic check - feed type must be 1, 2 or 3
# since the model was only ever trained on these 3 values
# ---------------------------------------------------

if feed_type_code not in [1, 2, 3]:
    print("")
    print("Warning: Invalid feed type entered. Please enter 1, 2 or 3.")
    print("Continuing with the entered value, but prediction may not be reliable.")

user_input = [[feed_type_code, feeding_amount_grams]]

# ---------------------------------------------------
# Step 6: Predict exact quality score using Linear Regression
# ---------------------------------------------------
#------------------------------------------------------
# trial code for maximum and minimum feeding amount and quality score
# Find the maximum feeding amount in the dataset
max_feed = df["feeding_amount_grams"].max()

if feeding_amount_grams > max_feed:
    print("\nWarning!")
    print("--------------------------------------------------------------------------")
    print("The entered feeding amount is higher than the maximum value in the dataset.")
    print("Overfeeding may reduce fish quality and the prediction may not be reliable.")

    print("--------------------------------------------------------------------------")



min_feed = df["feeding_amount_grams"].min()

if feeding_amount_grams < min_feed:
    print("\nWarning!")
    print("--------------------------------------------------------------------------")
    print("The entered feeding amount is lower than the minimum value in the dataset.")
    print("Underfeeding may result in poor fish growth and lower quality.")
    print("--------------------------------------------------------------------------")
#-----------------------------------------------------
predicted_quality = linear_model.predict(user_input)

print("")
print("Predicted fish quality score (Linear Regression):")
print(round(predicted_quality[0], 2))

# ---------------------------------------------------
# Step 7: Predict Good / Not Good category using Logistic Regression
# ---------------------------------------------------

predicted_class = logistic_model.predict(user_input)

print("")
print("Predicted quality category (Logistic Regression):")
if predicted_class[0] == 1:
    print("Result: Good quality fish expected")
else:
    print("Result: Average or below quality fish expected")

# ---------------------------------------------------
# Step 8: KMeans - group all fishes into quality clusters
# ---------------------------------------------------

sample_df = df

kmeans_data = sample_df[["feeding_amount_grams", "quality_score"]]

kmeans = KMeans(n_clusters=2, random_state=42)
kmeans.fit(kmeans_data)

sample_df["cluster"] = kmeans.labels_

print("")
print("First 5 rows of clustered data (out of 10,000):")
print(sample_df.head())

# ---------------------------------------------------
# Step 9: Plot the data using matplotlib
# ---------------------------------------------------

plt.scatter(sample_df["feeding_amount_grams"], sample_df["quality_score"], c=sample_df["cluster"], s=10)
plt.scatter(feeding_amount_grams, predicted_quality[0], marker="x", color="red")
plt.xlabel("Feeding Amount (grams)")
plt.ylabel("Quality Score")
plt.title("Fish Feeding Amount vs Quality Score ")
plt.legend(["Training Fish Data", "Your Predicted Fish"])
plt.savefig("actual_prediction.png")
plt.show()