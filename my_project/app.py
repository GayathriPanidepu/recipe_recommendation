import streamlit as st
st.set_page_config(
    page_title="AI Recipe Recommender",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded"
)

import pickle
import numpy as np
import pandas as pd
import easyocr
import tempfile
import os
import json
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import google.generativeai as genai
from PIL import Image
import time
from pathlib import Path

# ============================================================
# CONFIGURATION & SETUP
# ============================================================

FAV_DIR = r"D:\final_year_project\my_project\favourites"
MODEL_PATH = r"D:\final_year_project\my_project\recipe_recommender.pkl"
NUTRITION_CSV = r"D:\final_year_project\my_project\nutrition_5000.csv"

os.makedirs(FAV_DIR, exist_ok=True)

# Custom CSS for modern dark UI
st.markdown("""
<style>
    /* Global styling */
    .stApp {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    }
    
    .block-container {
        padding-top: 1rem !important;
        padding-bottom: 1rem !important;
        max-width: 1400px;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Main header */
    .main-header {
        font-size: 3.5rem;
        font-weight: 800;
        background: linear-gradient(120deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1.5rem 0;
        margin: 0 0 2rem 0;
        text-shadow: 0 0 30px rgba(102, 126, 234, 0.3);
    }
    
    /* Remove white backgrounds */
    .stTextInput > div > div {
        background-color: rgba(255, 255, 255, 0.05) !important;
        border: 2px solid rgba(102, 126, 234, 0.3) !important;
        border-radius: 12px !important;
        color: white !important;
    }
    
    .stTextArea > div > div {
        background-color: rgba(255, 255, 255, 0.05) !important;
        border: 2px solid rgba(102, 126, 234, 0.3) !important;
        border-radius: 12px !important;
    }
    
    .stTextArea textarea {
        background-color: transparent !important;
        color: white !important;
        font-size: 1.1rem !important;
    }
    
    /* Number inputs */
    .stNumberInput > div > div {
        background-color: rgba(255, 255, 255, 0.05) !important;
        border: 2px solid rgba(102, 126, 234, 0.3) !important;
        border-radius: 8px !important;
    }
    
    .stNumberInput input {
        color: white !important;
    }
    
    /* Selectbox */
    .stSelectbox > div > div {
        background-color: rgba(255, 255, 255, 0.05) !important;
        border: 2px solid rgba(102, 126, 234, 0.3) !important;
        border-radius: 8px !important;
        color: white !important;
    }
    
    /* Sliders */
    .stSlider > div > div > div {
        background-color: rgba(102, 126, 234, 0.2) !important;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(120deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        border: none !important;
        padding: 0.75rem 2rem !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        font-size: 1.05rem !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4) !important;
        width: 100% !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-3px) !important;
        box-shadow: 0 6px 25px rgba(102, 126, 234, 0.6) !important;
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #0f0f1e 100%) !important;
        border-right: 2px solid rgba(102, 126, 234, 0.2) !important;
    }
    
    [data-testid="stSidebar"] h1, 
    [data-testid="stSidebar"] h2, 
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p {
        color: white !important;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: transparent !important;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: rgba(255, 255, 255, 0.05) !important;
        border: 2px solid rgba(102, 126, 234, 0.3) !important;
        border-radius: 10px !important;
        color: white !important;
        padding: 1rem 2rem !important;
        font-weight: 600 !important;
    }
    
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        background: linear-gradient(120deg, #667eea 0%, #764ba2 100%) !important;
        border-color: transparent !important;
    }
    
    /* Expanders */
    .streamlit-expanderHeader {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.2) 0%, rgba(118, 75, 162, 0.2) 100%) !important;
        border: 2px solid rgba(102, 126, 234, 0.4) !important;
        color: white !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        font-size: 1.1rem !important;
    }
    
    .streamlit-expanderHeader:hover {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.3) 0%, rgba(118, 75, 162, 0.3) 100%) !important;
    }
    
    .streamlit-expanderContent {
        background-color: rgba(255, 255, 255, 0.02) !important;
        border: 2px solid rgba(102, 126, 234, 0.2) !important;
        border-top: none !important;
        border-radius: 0 0 12px 12px !important;
    }
    
    /* Metrics */
    .stMetric {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.15) 0%, rgba(118, 75, 162, 0.15) 100%) !important;
        padding: 1rem !important;
        border-radius: 10px !important;
        border: 2px solid rgba(102, 126, 234, 0.3) !important;
    }
    
    .stMetric label {
        color: rgba(255, 255, 255, 0.8) !important;
        font-size: 0.9rem !important;
    }
    
    .stMetric div[data-testid="stMetricValue"] {
        color: white !important;
        font-size: 1.8rem !important;
        font-weight: 700 !important;
    }
    
    /* Progress bars */
    .stProgress > div > div {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%) !important;
    }
    
    /* File uploader */
    [data-testid="stFileUploader"] {
        background-color: rgba(255, 255, 255, 0.05) !important;
        border: 2px dashed rgba(102, 126, 234, 0.4) !important;
        border-radius: 12px !important;
        padding: 2rem !important;
    }
    
    [data-testid="stFileUploader"] label {
        color: white !important;
    }
    
    /* Info/Warning/Success boxes */
    .stAlert {
        background-color: rgba(255, 255, 255, 0.05) !important;
        border-left: 4px solid #667eea !important;
        border-radius: 8px !important;
        color: white !important;
    }
    
    /* Text color */
    p, label, span, div {
        color: rgba(255, 255, 255, 0.9) !important;
    }
    
    h1, h2, h3, h4, h5, h6 {
        color: white !important;
    }
    
    /* Markdown */
    .stMarkdown {
        color: white !important;
    }
    
    /* Remove extra spacing */
    .element-container {
        margin-bottom: 0.8rem;
    }
    
    /* Image styling */
    img {
        border-radius: 12px !important;
        border: 2px solid rgba(102, 126, 234, 0.3) !important;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def save_to_favourites(recipe_dict):
    """Save recipe to local system as JSON file."""
    try:
        filename = recipe_dict["title"].replace(" ", "_").replace("/", "_").lower() + ".json"
        filepath = os.path.join(FAV_DIR, filename)
        
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(recipe_dict, f, indent=4, ensure_ascii=False)
        
        return filepath
    except Exception as e:
        st.error(f"Error saving favorite: {str(e)}")
        return None

def load_favourites():
    """Load all saved favorite recipes."""
    all_favs = []
    try:
        if not os.path.exists(FAV_DIR):
            os.makedirs(FAV_DIR)
            return all_favs
            
        for file in os.listdir(FAV_DIR):
            if file.endswith(".json"):
                try:
                    with open(os.path.join(FAV_DIR, file), "r", encoding="utf-8") as f:
                        all_favs.append(json.load(f))
                except Exception as e:
                    st.sidebar.error(f"Error loading {file}: {str(e)}")
    except Exception as e:
        st.sidebar.error(f"Error accessing favorites folder: {str(e)}")
    return all_favs

def delete_favourite(recipe_title):
    """Delete a favorite recipe."""
    try:
        filename = recipe_title.replace(" ", "_").replace("/", "_").lower() + ".json"
        filepath = os.path.join(FAV_DIR, filename)
        if os.path.exists(filepath):
            os.remove(filepath)
            return True
    except Exception as e:
        st.error(f"Error deleting favorite: {str(e)}")
    return False

# ============================================================
# LOAD & PROCESS DATA
# ============================================================

@st.cache_resource(show_spinner=False)
def load_nutrition_data():
    """Load and process nutrition database."""
    try:
        nutrition_df = pd.read_csv(NUTRITION_CSV)
        nutrition_df['ingredient'] = nutrition_df['ingredient'].str.lower().str.strip()
        
        nutrition_dict = {}
        for _, row in nutrition_df.iterrows():
            nutrition_dict[row['ingredient']] = {
                'calories': row.get('calories', 0),
                'protein': row.get('protein', 0),
                'fat': row.get('fat', 0),
                'carbs': row.get('carbs', 0),
                'fiber': row.get('fiber', 0),
                'gi': row.get('gi', 0),
                'gl': row.get('gl', 0)
            }
        
        return nutrition_dict
    except Exception as e:
        st.error(f"Error loading nutrition data: {str(e)}")
        return {}

@st.cache_resource(show_spinner=False)
def load_model_data():
    """Load model data."""
    try:
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        
        recipes_df = model["recipes"].copy()
        vectorizer = model["vectorizer"]
        
        required_columns = {
            "servings": 2, "time": 30, "protein": 0, "fat": 0,
            "carbs": 0, "calories": 0, "gi": 50, "gl": 10
        }
        
        for col, default in required_columns.items():
            if col not in recipes_df.columns:
                recipes_df[col] = default
        
        return {
            "recipes": recipes_df,
            "vectorizer": vectorizer
        }
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None

def calculate_model_accuracy(recipes_df, vectorizer):
    """Calculate model accuracy using cross-validation approach."""
    try:
        if 'ingredient_text' not in recipes_df.columns:
            return 0.0
        
        # Use larger sample for more accurate results
        sample_size = min(1000, len(recipes_df))
        test_df = recipes_df.sample(n=sample_size, random_state=42)
        
        correct_matches = 0
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for idx_num, (idx, row) in enumerate(test_df.iterrows()):
            query = row['ingredient_text']
            
            # Calculate similarities
            user_vec = vectorizer.transform([query])
            recipe_vecs = vectorizer.transform(recipes_df['ingredient_text'])
            similarities = cosine_similarity(user_vec, recipe_vecs).flatten()
            
            # Check if original recipe is in top 5 matches
            top_5_indices = np.argsort(similarities)[-5:]
            
            if idx in top_5_indices:
                correct_matches += 1
            
            # Update progress every 10 iterations
            if idx_num % 10 == 0:
                progress = (idx_num + 1) / sample_size
                progress_bar.progress(progress)
                status_text.text(f"Testing recipe {idx_num + 1}/{sample_size}...")
        
        progress_bar.empty()
        status_text.empty()
        
        # Calculate accuracy
        accuracy = (correct_matches / sample_size) * 100
        
        return round(accuracy, 2)
        
    except Exception as e:
        st.error(f"Error calculating accuracy: {str(e)}")
        return 0.0

def calculate_nutrition_from_ingredients(ingredients_list, nutrition_dict):
    """Calculate total nutrition from ingredient list with improved matching."""
    total_nutrition = {
        'calories': 0, 'protein': 0, 'fat': 0, 'carbs': 0,
        'fiber': 0, 'gi': [], 'gl': []
    }
    
    matched_count = 0
    
    for ingredient in ingredients_list:
        ingredient_clean = ingredient.lower().strip()
        matched = False
        
        # Exact match first
        if ingredient_clean in nutrition_dict:
            for key in ['calories', 'protein', 'fat', 'carbs', 'fiber']:
                total_nutrition[key] += nutrition_dict[ingredient_clean][key]
            total_nutrition['gi'].append(nutrition_dict[ingredient_clean]['gi'])
            total_nutrition['gl'].append(nutrition_dict[ingredient_clean]['gl'])
            matched_count += 1
            matched = True
        
        # Partial match if exact match fails
        if not matched:
            for nutr_ingredient, nutr_values in nutrition_dict.items():
                # Check if ingredient name contains or is contained in nutrition DB entry
                if (ingredient_clean in nutr_ingredient or 
                    nutr_ingredient in ingredient_clean or
                    any(word in nutr_ingredient for word in ingredient_clean.split() if len(word) > 3)):
                    
                    for key in ['calories', 'protein', 'fat', 'carbs', 'fiber']:
                        total_nutrition[key] += nutr_values[key]
                    total_nutrition['gi'].append(nutr_values['gi'])
                    total_nutrition['gl'].append(nutr_values['gl'])
                    matched_count += 1
                    break
    
    # Average GI and GL
    if total_nutrition['gi']:
        total_nutrition['gi'] = sum(total_nutrition['gi']) / len(total_nutrition['gi'])
    else:
        total_nutrition['gi'] = 0
        
    if total_nutrition['gl']:
        total_nutrition['gl'] = sum(total_nutrition['gl']) / len(total_nutrition['gl'])
    else:
        total_nutrition['gl'] = 0
    
    return total_nutrition

# ============================================================
# IMAGE PROCESSING
# ============================================================

@st.cache_resource(show_spinner=False)
def initialize_ocr():
    """Initialize EasyOCR reader once."""
    return easyocr.Reader(['en'], gpu=False)

def extract_text_from_image(img_path, reader):
    """Extract text from image using OCR."""
    try:
        result = reader.readtext(img_path, detail=0)
        return " ".join(result)
    except Exception as e:
        st.error(f"OCR Error: {str(e)}")
        return ""

def analyze_image_with_gemini(image_path):
    """Use Gemini API for ingredient detection from images."""
    try:
        if "GEMINI_API_KEY" not in st.secrets:
            st.warning("⚠️ Gemini API key not configured. Please add it to secrets.toml")
            return None
        
        genai.configure(api_key=st.secrets["GEMINI_API_KEY"])
        
        img = Image.open(image_path)
        
        model_names = [
            'gemini-2.0-flash-exp',
            'gemini-1.5-pro-002',
            'gemini-1.5-flash-002',
            'gemini-1.5-flash',
            'gemini-1.5-pro'
        ]
        
        model = None
        used_model = None
        
        for model_name in model_names:
            try:
                model = genai.GenerativeModel(model_name)
                used_model = model_name
                break
            except Exception:
                continue
        
        if model is None:
            st.error("❌ No available Gemini models.")
            return None
        
        prompt = """Analyze this food/ingredient image and list ALL visible ingredients.

Output format: comma-separated list (e.g., "tomato, onion, garlic, chicken, rice")

Rules:
- For prepared dishes: identify likely ingredients
- For raw ingredients: list what you see
- Be specific (e.g., "red bell pepper" not just "vegetable")
- Include seasonings if visible
- If no food visible, respond: "no food detected"

List only food ingredients, nothing else."""
        
        response = model.generate_content([prompt, img])
        
        if response and response.text:
            extracted_text = response.text.strip()
            
            if "no food detected" in extracted_text.lower():
                st.info(f"🤖 Using model: {used_model}")
                return None
            
            st.success(f"🤖 Using model: {used_model}")
            return extracted_text
        
        return None
        
    except Exception as e:
        error_msg = str(e)
        if "quota" in error_msg.lower() or "limit" in error_msg.lower():
            st.error("❌ API quota exceeded. Try again tomorrow.")
        else:
            st.error(f"❌ Gemini API Error: {error_msg}")
        return None

# ============================================================
# RECOMMENDATION ENGINE
# ============================================================

def nutrition_score(row, filters):
    """Calculate nutrition matching score."""
    score = 0
    max_score = 0
    
    nutrition_fields = ["protein", "fat", "carbs", "calories", "gi", "gl"]
    
    for field in nutrition_fields:
        if filters.get(field) is not None and filters[field] > 0:
            max_score += 1
            if row[field] <= filters[field]:
                score += 1
    
    return score / max_score if max_score > 0 else 1.0

def macro_percentage_match(row, pct):
    """Calculate macro percentage matching score."""
    try:
        recipe_total = row["protein"] + row["fat"] + row["carbs"]
        
        if recipe_total < 1:
            return 0.5
        
        rp = (row["protein"] / recipe_total) * 100
        rf = (row["fat"] / recipe_total) * 100
        rc = (row["carbs"] / recipe_total) * 100
        
        sp = pct["protein_pct"]
        sf = pct["fat_pct"]
        sc = pct["carb_pct"]
        
        diff = (
            abs(rp - sp) * 0.4 +
            abs(rf - sf) * 0.3 +
            abs(rc - sc) * 0.3
        )
        
        score = max(0, (100 - diff) / 100)
        return score
        
    except:
        return 0.5

def recommend_recipes(user_input, filters, pct, recipes_df, vectorizer, nutrition_dict):
    """Enhanced recommendation engine with accurate nutrition calculation."""
    
    start_time = time.time()
    
    df = recipes_df.copy()
    
    # Calculate text similarity
    user_vec = vectorizer.transform([user_input])
    recipe_vecs = vectorizer.transform(df["ingredient_text"])
    similarities = cosine_similarity(user_vec, recipe_vecs).flatten()
    
    df["text_score"] = similarities
    
    # Apply filters
    if filters.get("servings") and filters["servings"] > 0:
        df = df[df["servings"] >= filters["servings"]]
    
    if filters.get("max_time") and filters["max_time"] > 0:
        df = df[df["time"] <= filters["max_time"]]
    
    # Calculate scores
    df["nutri_score"] = df.apply(lambda r: nutrition_score(r, filters), axis=1)
    df["pct_score"] = df.apply(lambda r: macro_percentage_match(r, pct), axis=1)
    
    # Weighted final score (emphasizing ingredient match)
    df["final_score"] = (
        0.60 * df["text_score"] +
        0.25 * df["nutri_score"] +
        0.15 * df["pct_score"]
    )
    
    df = df.sort_values(by="final_score", ascending=False).head(10)
    
    results = []
    for _, row in df.iterrows():
        ingredients_list = row["ingredients"] if isinstance(row["ingredients"], list) else []
        calculated_nutrition = calculate_nutrition_from_ingredients(ingredients_list, nutrition_dict)
        
        results.append({
            "title": row.get("title", "Untitled Recipe"),
            "ingredients": ingredients_list,
            "directions": row.get("directions", []),
            "score": float(row["final_score"]),
            "nutrition": calculated_nutrition,
            "servings": int(row.get("servings", 2)),
            "time": int(row.get("time", 30)),
            "reason": {
                "ingredient_match": f"{float(row['text_score'])*100:.1f}%",
                "nutrition_match": f"{float(row['nutri_score'])*100:.1f}%",
                "macro_match": f"{float(row['pct_score'])*100:.1f}%"
            }
        })
    
    processing_time = time.time() - start_time
    
    return results, processing_time

# ============================================================
# MAIN APPLICATION
# ============================================================

def main():
    # Initialize session state
    if 'accuracy_calculated' not in st.session_state:
        st.session_state.accuracy_calculated = False
        st.session_state.accuracy_value = None
    
    # Load data
    with st.spinner("🔄 Loading AI models and nutrition database..."):
        model_data = load_model_data()
        nutrition_dict = load_nutrition_data()
        ocr_reader = initialize_ocr()
    
    if not model_data:
        st.error("❌ Failed to load model. Please check file paths.")
        return
    
    recipes_df = model_data["recipes"]
    vectorizer = model_data["vectorizer"]
    
    # Header
    st.markdown('<h1 class="main-header">🍽️ AI Recipe Recommender</h1>', unsafe_allow_html=True)
    
    # Main tabs
    tab1, tab2, tab3 = st.tabs(["📝 Text Input", "📷 Image Upload", "⭐ Favorites"])
    
    # Sidebar filters
    with st.sidebar:
        st.header("🎛️ Filters & Preferences")
        
        st.subheader("⏱️ Basic Filters")
        
        filters = {
            "servings": st.number_input("Minimum Servings", 0, 20, 0, help="0 = no filter"),
            "max_time": st.number_input("Max Cooking Time (min)", 0, 300, 0, help="0 = no filter"),
        }
        
        st.markdown("---")
        st.subheader("🥗 Nutrition Limits")
        
        filters.update({
            "protein": st.number_input("Max Protein (g)", 0, 300, 0, help="0 = no filter"),
            "fat": st.number_input("Max Fat (g)", 0, 300, 0, help="0 = no filter"),
            "carbs": st.number_input("Max Carbs (g)", 0, 500, 0, help="0 = no filter"),
            "calories": st.number_input("Max Calories", 0, 3000, 0, help="0 = no filter"),
            "gi": st.number_input("Max Glycemic Index", 0, 100, 0, help="0 = no filter"),
            "gl": st.number_input("Max Glycemic Load", 0, 100, 0, help="0 = no filter")
        })
        
        st.markdown("---")
        st.subheader("🎯 Preset Modes")
        
        mode = st.selectbox(
            "Quick Preset",
            ["Custom", "High Protein", "Low Fat", "Low Carb", "Low GI", "Balanced"]
        )
        
        if mode == "High Protein":
            filters.update({"protein": 100, "fat": 50, "carbs": 100})
        elif mode == "Low Fat":
            filters.update({"fat": 15, "calories": 500})
        elif mode == "Low Carb":
            filters.update({"carbs": 30, "calories": 600})
        elif mode == "Low GI":
            filters.update({"gi": 55, "gl": 10})
        elif mode == "Balanced":
            filters.update({"protein": 50, "fat": 30, "carbs": 80, "calories": 600})
        
        st.markdown("---")
        st.subheader("📊 Macro Distribution")
        
        pct = {
            "protein_pct": st.slider("Protein %", 0, 100, 30, 5),
            "fat_pct": st.slider("Fat %", 0, 100, 25, 5),
            "carb_pct": st.slider("Carbs %", 0, 100, 45, 5),
        }
        
        total_pct = pct["protein_pct"] + pct["fat_pct"] + pct["carb_pct"]
        if total_pct != 100:
            st.warning(f"⚠️ Total: {total_pct}% (should be 100%)")
        
        st.markdown("---")
        
        # Model Accuracy Button
        if st.button("📊 Calculate Model Accuracy", use_container_width=True):
            with st.spinner("🔄 Calculating model accuracy..."):
                accuracy = calculate_model_accuracy(recipes_df, vectorizer)
                st.session_state.accuracy_calculated = True
                st.session_state.accuracy_value = accuracy
                st.success(f"✅ Model Accuracy: {accuracy}%")
        
        if st.session_state.accuracy_calculated:
            st.info(f"🎯 Current Accuracy: **{st.session_state.accuracy_value}%**")
        
        st.markdown("---")
        
        if st.button("🔄 Reset All Filters", use_container_width=True):
            st.rerun()
    
    # TAB 1: Text Input
    with tab1:
        st.subheader("Enter Your Ingredients")
        
        user_text = st.text_area(
            "Type ingredients (comma separated):",
            placeholder="e.g., chicken breast, tomato, onion, garlic, olive oil, basil",
            height=150,
            key="text_input"
        )
        
        if st.button("🔍 Find Recipes", type="primary", use_container_width=True):
            if user_text.strip():
                with st.spinner("🔮 Finding perfect recipes for you..."):
                    recs, proc_time = recommend_recipes(
                        user_text, filters, pct, recipes_df, vectorizer, nutrition_dict
                    )
                
                st.success(f"✅ Found {len(recs)} recipes in {proc_time:.2f}s")
                
                if not recs:
                    st.warning("😕 No recipes found. Try adjusting your filters or using different ingredients.")
                else:
                    display_recommendations(recs)
            else:
                st.warning("⚠️ Please enter some ingredients first!")
    
    # TAB 2: Image Upload
    with tab2:
        st.subheader("Upload Ingredient Image")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            img_file = st.file_uploader(
                "Choose an image",
                type=["jpg", "jpeg", "png"],
                help="Upload a clear image of ingredients or a prepared dish"
            )
        
        with col2:
            st.info("💡 **Tips:**\n\n✓ Good lighting\n✓ Clear focus\n✓ Visible items")
        
        if img_file:
            st.image(img_file, caption="Uploaded Image", use_column_width=True)
            
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
                tmp.write(img_file.read())
                img_path = tmp.name
            
            with st.spinner("🔍 Analyzing image with OCR..."):
                extracted_text = extract_text_from_image(img_path, ocr_reader)
            
            if not extracted_text or len(extracted_text.strip()) < 5:
                st.info("📸 No text found. Trying AI vision analysis...")
                
                with st.spinner("🤖 Analyzing with Gemini AI..."):
                    extracted_text = analyze_image_with_gemini(img_path)
                
                if extracted_text:
                    st.success(f"✅ **AI Detected:** {extracted_text}")
                else:
                    st.error("❌ Could not identify ingredients. Please try a clearer image.")
                    extracted_text = ""
            else:
                st.success(f"✅ **OCR Found:** {extracted_text}")
            
            if extracted_text and st.button("🔍 Find Recipes from Image", type="primary", use_container_width=True):
                with st.spinner("🔮 Finding recipes..."):
                    recs, proc_time = recommend_recipes(
                        extracted_text, filters, pct, recipes_df, vectorizer, nutrition_dict
                    )
                
                st.success(f"✅ Found {len(recs)} recipes in {proc_time:.2f}s")
                
                if not recs:
                    st.warning("😕 No matching recipes. Try different ingredients or adjust filters.")
                else:
                    display_recommendations(recs)
    
    # TAB 3: Favorites
    with tab3:
        st.subheader("⭐ Your Favorite Recipes")
        
        favs = load_favourites()
        
        if not favs:
            st.info("📝 No favorites yet! Start adding recipes you love.")
        else:
            st.success(f"✨ You have {len(favs)} favorite recipe(s)")
            
            for idx, fav in enumerate(favs):
                with st.expander(f"⭐ {fav['title']}", expanded=False):
                    col1, col2 = st.columns([3, 1])
                    
                    with col1:
                        st.markdown("### 🥘 Ingredients")
                        ingredients = fav.get('ingredients', [])
                        if isinstance(ingredients, list):
                            for ing in ingredients:
                                st.write(f"• {ing}")
                        else:
                            st.write(ingredients)
                        
                        st.markdown("### 📝 Directions")
                        directions = fav.get('directions', [])
                        if isinstance(directions, list):
                            for i, step in enumerate(directions, 1):
                                st.write(f"**{i}.** {step}")
                        else:
                            st.write(directions)
                    
                    with col2:
                        if 'nutrition' in fav:
                            st.markdown("### 📊 Nutrition")
                            nutr = fav['nutrition']
                            st.metric("Calories", f"{nutr.get('calories', 0):.0f}")
                            st.metric("Protein", f"{nutr.get('protein', 0):.1f}g")
                            st.metric("Fat", f"{nutr.get('fat', 0):.1f}g")
                            st.metric("Carbs", f"{nutr.get('carbs', 0):.1f}g")
                        
                        if 'servings' in fav:
                            st.markdown("### ⏱️ Details")
                            st.write(f"👥 Servings: **{fav.get('servings', 'N/A')}**")
                            st.write(f"⏰ Time: **{fav.get('time', 'N/A')} min**")
                        
                        if st.button(f"🗑️ Remove", key=f"del_{idx}", use_container_width=True):
                            if delete_favourite(fav['title']):
                                st.success("✅ Removed from favorites!")
                                time.sleep(0.5)
                                st.rerun()

def display_recommendations(recs):
    """Display recipe recommendations in a beautiful format."""
    for idx, rec in enumerate(recs, 1):
        with st.expander(f"#{idx} {rec['title']} — Match Score: {rec['score']*100:.1f}%", expanded=(idx==1)):
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.markdown("### 🥘 Ingredients")
                ingredients = rec.get('ingredients', [])
                if isinstance(ingredients, list):
                    for ing in ingredients:
                        st.write(f"• {ing}")
                else:
                    st.write(ingredients)
                
                st.markdown("### 👨‍🍳 Directions")
                directions = rec.get('directions', [])
                if isinstance(directions, list):
                    for i, step in enumerate(directions, 1):
                        st.write(f"**{i}.** {step}")
                else:
                    st.write(directions)
            
            with col2:
                st.markdown("### 📊 Nutrition Info")
                nutr = rec.get('nutrition', {})
                
                st.metric("⚡ Calories", f"{nutr.get('calories', 0):.0f} kcal")
                st.metric("💪 Protein", f"{nutr.get('protein', 0):.1f} g")
                st.metric("🥑 Fat", f"{nutr.get('fat', 0):.1f} g")
                st.metric("🌾 Carbs", f"{nutr.get('carbs', 0):.1f} g")
                st.metric("🍃 Fiber", f"{nutr.get('fiber', 0):.1f} g")
                
                st.markdown("---")
                st.markdown("### ⏱️ Details")
                st.write(f"👥 Servings: **{rec.get('servings', 'N/A')}**")
                st.write(f"⏰ Time: **{rec.get('time', 'N/A')} min**")
                
                st.markdown("---")
                st.markdown("### 🎯 Match Breakdown")
                reason = rec.get('reason', {})
                
                ing_match = float(reason.get('ingredient_match', '0').replace('%', ''))
                st.progress(ing_match/100)
                st.caption(f"Ingredient: {reason.get('ingredient_match', 'N/A')}")
                
                nutr_match = float(reason.get('nutrition_match', '0').replace('%', ''))
                st.progress(nutr_match/100)
                st.caption(f"Nutrition: {reason.get('nutrition_match', 'N/A')}")
                
                macro_match = float(reason.get('macro_match', '0').replace('%', ''))
                st.progress(macro_match/100)
                st.caption(f"Macros: {reason.get('macro_match', 'N/A')}")
            
            if st.button(f"⭐ Add to Favorites", key=f"fav_{idx}_{rec['title'][:20]}", use_container_width=True):
                filepath = save_to_favourites(rec)
                if filepath:
                    st.success(f"✅ Added '{rec['title']}' to favorites!")
                    st.balloons()

if __name__ == "__main__":
    main()