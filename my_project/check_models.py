import google.generativeai as genai

# Replace with your actual API key
API_KEY = "AIzaSyDa2RDu_PwMiEDsy3Fza3fivHcs7JeP5P4"

genai.configure(api_key=API_KEY)

print("=" * 60)
print("AVAILABLE GEMINI MODELS FOR YOUR API KEY")
print("=" * 60)

available_models = []

for model in genai.list_models():
    if 'generateContent' in model.supported_generation_methods:
        print(f"\n✅ Model: {model.name}")
        print(f"   Display Name: {model.display_name}")
        print(f"   Supports Vision: {'vision' in model.name.lower() or '1.5' in model.name}")
        available_models.append(model.name)

print("\n" + "=" * 60)
print(f"TOTAL MODELS AVAILABLE: {len(available_models)}")
print("=" * 60)

if available_models:
    print("\n📋 List of model names to use:")
    for model in available_models:
        print(f"   - {model}")
else:
    print("\n❌ No models found! Check your API key.")