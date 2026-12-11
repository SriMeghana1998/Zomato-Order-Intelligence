
import pandas as pd
from sklearn.model_selection import train_test_split

# Load interaction data
interactions = pd.read_csv("data/interactions.csv")

# Dataset information
print("Total ratings:", len(interactions))
print("Unique users:", interactions["user_id"].nunique())
print("Unique restaurants:", interactions["restaurant_id"].nunique())

# Calculate matrix sparsity
total_pairs = (
    interactions["user_id"].nunique()
    * interactions["restaurant_id"].nunique()
)

sparsity = 1 - (len(interactions) / total_pairs)

print("Matrix sparsity:", round(sparsity, 4))

# Split ratings into training and testing
train_data, test_data = train_test_split(
    interactions,
    test_size=0.20,
    random_state=42
)

print("\nTRAINING AND TESTING SPLIT")
print("Training ratings:", len(train_data))
print("Testing ratings:", len(test_data))

print(
    "Training percentage:",
    round(len(train_data) / len(interactions) * 100, 2)
)

print(
    "Testing percentage:",
    round(len(test_data) / len(interactions) * 100, 2)
)

print("\nTask 5, Step 2 completed successfully.")



# --------------------------------------------------
# STEP 3: USER-RESTAURANT RATING MATRIX
# --------------------------------------------------

# Build matrix using training data only
rating_matrix = train_data.pivot(
    index="user_id",
    columns="restaurant_id",
    values="rating"
)

print("\nRATING MATRIX")
print("Matrix shape:", rating_matrix.shape)

# Calculate user mean ratings from training data only
user_means = train_data.groupby("user_id")["rating"].mean()

print("\nUSER MEAN RATINGS")
print("Number of users:", len(user_means))
print("Average user rating:", round(user_means.mean(), 4))

# Mean-centre ratings
centered_matrix = rating_matrix.sub(user_means, axis=0)

# Replace unrated restaurants with zero
centered_matrix = centered_matrix.fillna(0)

print("\nMEAN-CENTRED MATRIX")
print("Matrix shape:", centered_matrix.shape)
print("Missing values:", centered_matrix.isnull().sum().sum())

print("\nSample mean-centred ratings:")
print(centered_matrix.iloc[:5, :8].round(3))

print("\nTask 5, Step 3 completed successfully.")


# STEP 4: ITEM-ITEM COSINE SIMILARITY

from sklearn.metrics.pairwise import cosine_similarity

# Calculate similarity between restaurants (columns)
item_similarity = cosine_similarity(centered_matrix.T)

# Convert to DataFrame for easier access
item_similarity_df = pd.DataFrame(
    item_similarity,
    index=centered_matrix.columns,
    columns=centered_matrix.columns
)

print("\nITEM-ITEM SIMILARITY")
print("Similarity matrix shape:", item_similarity_df.shape)

# Display similarity examples
print("\nFirst 5 restaurants similarity:")
print(item_similarity_df.iloc[:5, :5].round(3))

# Check positive similarities
positive_similarities = (
    item_similarity_df.where(item_similarity_df > 0).count().sum()
    - len(item_similarity_df)
)

print("\nPositive restaurant similarities:", positive_similarities)

print("\nTask 5, Step 4 completed successfully.")


# STEP 5: RATING PREDICTION FUNCTION

def predict_rating(user_id, restaurant_id):

    # If user has no training ratings, use global training mean
    if user_id not in user_means.index:
        return train_data["rating"].mean()

    user_mean = user_means.loc[user_id]

    # Restaurants rated by this user
    user_ratings = rating_matrix.loc[user_id].dropna()

    # Keep only positive similarities with target restaurant
    similarities = item_similarity_df.loc[
        restaurant_id, user_ratings.index
    ]

    similarities = similarities[similarities > 0]

    # If no positive neighbours, use user's mean
    if similarities.empty:
        return user_mean

    # Sort by similarity descending, restaurant ID ascending
    neighbours = sorted(
        similarities.items(),
        key=lambda x: (-x[1], x[0])
    )[:10]

    numerator = 0
    denominator = 0

    for neighbour_id, similarity in neighbours:

        centred_rating = (
            rating_matrix.loc[user_id, neighbour_id] - user_mean
        )

        numerator += similarity * centred_rating
        denominator += abs(similarity)

    if denominator == 0:
        return user_mean

    prediction = user_mean + (numerator / denominator)

    return prediction


print("\nPREDICTION FUNCTION TEST")

test_prediction = predict_rating(
    test_data.iloc[0]["user_id"],
    test_data.iloc[0]["restaurant_id"]
)

print("Sample user:", test_data.iloc[0]["user_id"])
print("Sample restaurant:", test_data.iloc[0]["restaurant_id"])
print("Actual rating:", test_data.iloc[0]["rating"])
print("Predicted rating:", round(test_prediction, 4))

print("\nTask 5, Step 5 completed successfully.")


# STEP 6: EVALUATE RECOMMENDER USING RMSE

from sklearn.metrics import mean_squared_error
import numpy as np

# Actual ratings from test data
y_actual = test_data["rating"].values

# Baseline: predict global training average
global_mean = train_data["rating"].mean()

baseline_predictions = np.full(
    len(test_data),
    global_mean
)

# Item-based collaborative filtering predictions
item_predictions = []

for _, row in test_data.iterrows():

    prediction = predict_rating(
        row["user_id"],
        row["restaurant_id"]
    )

    item_predictions.append(prediction)

# Calculate RMSE
baseline_rmse = np.sqrt(
    mean_squared_error(y_actual, baseline_predictions)
)

item_rmse = np.sqrt(
    mean_squared_error(y_actual, item_predictions)
)

print("\nRECOMMENDER MODEL EVALUATION")
print("Test records:", len(test_data))
print("Global mean rating:", round(global_mean, 4))
print("Baseline RMSE:", round(baseline_rmse, 4))
print("Item-based CF RMSE:", round(item_rmse, 4))

improvement = (
    (baseline_rmse - item_rmse) / baseline_rmse
) * 100

print("RMSE improvement:", round(improvement, 2), "%")

if item_rmse < baseline_rmse:
    print("Result: Item-based recommender outperforms baseline.")
else:
    print("Result: Item-based recommender does not outperform baseline.")

print("\nTask 5, Step 6 completed successfully.")


# STEP 7: FINAL TOP-5 RESTAURANT RECOMMENDATIONS

# Refit using all available interactions
all_matrix = interactions.pivot(
    index="user_id",
    columns="restaurant_id",
    values="rating"
)

all_user_means = interactions.groupby("user_id")["rating"].mean()
all_global_mean = interactions["rating"].mean()

# Mean-centre ratings
all_centered = all_matrix.sub(all_user_means, axis=0).fillna(0)

# Calculate final item-item similarities
all_similarity = pd.DataFrame(
    cosine_similarity(all_centered.T),
    index=all_centered.columns,
    columns=all_centered.columns
)


def predict_final_rating(user_id, restaurant_id):

    if user_id not in all_user_means.index:
        return all_global_mean

    user_mean = all_user_means.loc[user_id]
    user_ratings = all_matrix.loc[user_id].dropna()

    similarities = all_similarity.loc[
        restaurant_id, user_ratings.index
    ]

    similarities = similarities[similarities > 0]

    if similarities.empty:
        return user_mean

    neighbours = sorted(
        similarities.items(),
        key=lambda x: (-x[1], x[0])
    )[:10]

    numerator = 0
    denominator = 0

    for neighbour_id, similarity in neighbours:

        centred_rating = (
            all_matrix.loc[user_id, neighbour_id] - user_mean
        )

        numerator += similarity * centred_rating
        denominator += abs(similarity)

    if denominator == 0:
        return user_mean

    return user_mean + numerator / denominator


print("\nTOP-5 RESTAURANT RECOMMENDATIONS")

for user_id in [1, 2, 3]:

    # Restaurants already rated by this user
    rated_restaurants = set(
        all_matrix.loc[user_id].dropna().index
    )

    # Recommend only unrated restaurants
    recommendations = []

    for restaurant_id in all_matrix.columns:

        if restaurant_id not in rated_restaurants:

            predicted_rating = predict_final_rating(
                user_id,
                restaurant_id
            )

            recommendations.append(
                (restaurant_id, predicted_rating)
            )

    # Sort by rounded prediction, then restaurant ID
    recommendations.sort(
        key=lambda x: (-round(x[1], 6), x[0])
    )

    print(f"\nUser {user_id}")

    for restaurant_id, predicted_rating in recommendations[:5]:

        print(
            f"Restaurant {restaurant_id}: "
            f"Predicted rating = {predicted_rating:.4f}"
        )

print("\nTask 5, Step 7 completed successfully.")
