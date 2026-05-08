import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# Load data
movies = pd.read_csv("movies.csv")
ratings = pd.read_csv("ratings.csv")

# Merge datasets
data = pd.merge(ratings, movies, on="movieId")

# Create user-movie matrix
user_movie_matrix = data.pivot_table(
    index='userId',
    columns='title',
    values='rating'
).fillna(0)

# Compute similarity
movie_similarity = cosine_similarity(user_movie_matrix.T)

movie_similarity_df = pd.DataFrame(
    movie_similarity,
    index=user_movie_matrix.columns,
    columns=user_movie_matrix.columns
)

# Recommendation function
def recommend_movies(movie_name):
    similar = movie_similarity_df[movie_name].sort_values(ascending=False)
    return similar.iloc[1:6]

# Test
print("Recommended Movies:\n")
print(recommend_movies("Toy Story (1995)"))
print(recommend_movies("Copycat (1995)"))