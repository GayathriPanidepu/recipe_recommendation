import requests
from bs4 import BeautifulSoup
import pandas as pd
from tqdm import tqdm
import time
import os

HEADERS = {"User-Agent": "Mozilla/5.0"}
CSV_FILE = "indian_healthy_recipes_fixed.csv"

# 🔑 CATEGORY → RECIPE TYPE MAP
CATEGORY_MAP = {
    # Existing
    "https://www.indianhealthyrecipes.com/recipes/chicken-recipes/": ["lunch", "dinner", "non veg"],
    "https://www.indianhealthyrecipes.com/recipes/egg-recipes/": ["breakfast", "lunch", "non veg"],
    "https://www.indianhealthyrecipes.com/recipes/fish-recipes/": ["lunch", "dinner", "non veg"],
    "https://www.indianhealthyrecipes.com/recipes/non-veg/": ["lunch", "dinner", "non veg"],

    "https://www.indianhealthyrecipes.com/recipes/indian-breakfast/": ["breakfast", "veg"],
    "https://www.indianhealthyrecipes.com/recipes/snacks/": ["snacks", "veg"],
    "https://www.indianhealthyrecipes.com/rice-recipes/": ["lunch", "dinner", "veg"],
    "https://www.indianhealthyrecipes.com/recipes/veg-curry/": ["lunch", "dinner", "veg"],
    "https://www.indianhealthyrecipes.com/recipes/lunch-box/": ["lunch", "veg"],
    "https://www.indianhealthyrecipes.com/recipes/veg-recipes/": ["veg"],
    "https://www.indianhealthyrecipes.com/recipes/dal-recipes/": ["dal", "veg"],

    # Regional / Special
    "https://www.indianhealthyrecipes.com/recipes/hyderabadi-restaurant-styles/": ["lunch", "dinner", "hyderabadi"],
    "https://www.indianhealthyrecipes.com/recipes/andhra-veg/": ["lunch", "dinner", "andhra", "veg"],
    "https://www.indianhealthyrecipes.com/recipes/south-indian-recipes-food/": ["south indian", "veg"],
    "https://www.indianhealthyrecipes.com/recipes/north-indian-vegeterian/": ["north indian", "veg"],
    "https://www.indianhealthyrecipes.com/recipes/pickle-recipes/": ["pickle", "veg"],
    "https://www.indianhealthyrecipes.com/recipes/sweets-desserts/": ["dessert", "sweets", "veg"]
}


def get_recipe_links(category_url):
    response = requests.get(category_url, headers=HEADERS, timeout=15)
    soup = BeautifulSoup(response.text, "html.parser")

    links = set()
    for a in soup.select("h2.entry-title a"):
        href = a.get("href")
        if href and href.startswith("https://www.indianhealthyrecipes.com"):
            links.add(href)

    return list(links)


def infer_diet_goal_and_type(ingredients_text):
    text = ingredients_text.lower()

    if any(x in text for x in ["chicken", "egg", "fish", "mutton"]):
        return "muscle gain", "high protein"
    if "dal" in text or "lentil" in text:
        return "heart health", "high fiber"
    if "pickle" in text:
        return "digestive health", "low carb"
    if "sweet" in text or "jaggery" in text:
        return "balanced diet", "moderate carbs"

    return "weight loss", "low fat"


def scrape_recipe(recipe_url, recipe_types):
    response = requests.get(recipe_url, headers=HEADERS, timeout=15)
    soup = BeautifulSoup(response.text, "html.parser")

    try:
        name = soup.find("h1").get_text(strip=True)
    except:
        return None

    # Ingredients
    ingredients = [
        li.get_text(" ", strip=True)
        for li in soup.select("div.wprm-recipe-ingredients li")
    ]
    ingredients_text = ", ".join(ingredients)

    # Instructions
    instructions = [
        li.get_text(" ", strip=True)
        for li in soup.select("div.wprm-recipe-instructions li")
    ]
    instructions_text = " ".join(instructions)

    # ✅ REAL IMAGE FIX
    image = ""
    img = soup.select_one("div.wprm-recipe-image img")
    if img:
        image = (
            img.get("data-lazy-src")
            or img.get("data-src")
            or img.get("src")
            or ""
        )
        if image.startswith("data:image"):
            image = ""

    diet_goal, diet_type = infer_diet_goal_and_type(ingredients_text)

    return {
        "recipe_name": name,
        "recipe_type": ",".join(recipe_types),
        "calories_kcal": "",
        "protein_g": "",
        "carbohydrates_g": "",
        "fat_g": "",
        "ingredients": ingredients_text,
        "instructions": instructions_text,
        "diet_goal": diet_goal,
        "diet_type": diet_type,
        "imageurl": image
    }


def main():
    if os.path.exists(CSV_FILE):
        existing_df = pd.read_csv('indian_healthy_recipes_fixed.csv')
        existing_names = set(existing_df["recipe_name"].str.lower())
    else:
        existing_df = pd.DataFrame()
        existing_names = set()

    new_data = []

    for category_url, recipe_types in CATEGORY_MAP.items():
        print(f"\n🔍 Scraping → {category_url}")
        links = get_recipe_links(category_url)

        for link in tqdm(links):
            data = scrape_recipe(link, recipe_types)
            if data and data["recipe_name"].lower() not in existing_names:
                new_data.append(data)
                existing_names.add(data["recipe_name"].lower())
            time.sleep(1)

    if new_data:
        new_df = pd.DataFrame(new_data)
        final_df = pd.concat([existing_df, new_df], ignore_index=True)
        final_df.to_csv(CSV_FILE, index=False)
    else:
        final_df = existing_df

    print("\n✅ SCRAPING COMPLETE")
    print(f"🆕 New recipes added: {len(new_data)}")
    print(f"📊 Total recipes in CSV: {len(final_df)}")


if __name__ == "__main__":
    main()
