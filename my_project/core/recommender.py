# core/recommender.py
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

class RecipeRecommender:
    def __init__(self, recipe_data_path="data/recipes.csv"):
        self.df = pd.read_csv(recipe_data_path)

    def match_ingredients(self, detected, manual_input):
        all_ingredients = set(detected + manual_input)
        
        self.df["match_score"] = self.df["ingredients"].apply(
            lambda x: len(all_ingredients.intersection(x.split(",")))
        )

        return self.df.sort_values(by="match_score", ascending=False)

    def apply_nutrition_preferences(self, df, user_targets):
        # Convert to vector ranking
        nutr_cols = ["protein", "fat", "carbs", "gi"]
        df["nutrition_vector"] = df[nutr_cols].values.tolist()

        target_vec = [[user_targets[k] for k in nutr_cols]]

        df["nutrition_similarity"] = cosine_similarity(
            list(df["nutrition_vector"]),
            target_vec
        )

        return df.sort_values(
            by=["match_score", "nutrition_similarity"], ascending=False
        )
