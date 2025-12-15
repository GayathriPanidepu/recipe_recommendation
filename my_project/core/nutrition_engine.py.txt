# core/nutrition_engine.py
import pandas as pd

class NutritionEngine:
    def __init__(self, recipe_dataset_path="data/recipes.csv"):
        self.recipes = pd.read_csv(recipe_dataset_path)

    def calculate_recipe_nutrition(self, recipe):
        nutrition_fields = ["protein", "fat", "carbs", "calories", "gi", "gl"]
        totals = {n: 0 for n in nutrition_fields}

        for _, row in recipe.iterrows():
            for n in nutrition_fields:
                totals[n] += row[n]

        return totals

    def filter_by_nutrition(self, user_filters):
        df = self.recipes.copy()

        for key, (min_v, max_v) in user_filters.items():
            df = df[(df[key] >= min_v) & (df[key] <= max_v)]

        return df
