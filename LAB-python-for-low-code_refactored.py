# %% [markdown]
# ##### LAB | API Calling to ChatGPT

# %%

from datasets import load_dataset
import requests
from PIL import Image
import pandas as pd

# %%
from dotenv import load_dotenv
import os

# Load environment variables from .env file
load_dotenv()

# Get the API key
api_key = os.getenv("OPENAI_API_KEY")

# Verify it loaded correctly
if api_key:
    print("✓ API key loaded successfully!")
else:
    print("✗ API key not found, check your .env file")

# %%
from pathlib import Path

# Load dataset from HuggingFace
print("Loading product dataset...")

dataset = load_dataset("ashraq/fashion-product-images-small", split="train[:100]")  # First 100 samples
print(f"✓ Loaded {len(dataset)} products")
    
# Convert to pandas for easier manipulation
products_df = pd.DataFrame(dataset)
print(f"Dataset columns: {products_df.columns.tolist()}")

# Create images directory
images_dir = Path("product_images")
images_dir.mkdir(exist_ok=True)

print(f"\n✓ Dataset prepared!")
print(f"  Total products: {len(products_df)}")

# %%
import base64

def image_to_base64(image):
    """Convert a PIL image to base64 string"""
    import io
    buffer = io.BytesIO()
    image.save(buffer, format='JPEG')
    buffer.seek(0)
    encoded = base64.b64encode(buffer.read())
    return encoded.decode('utf-8')

# Convert product images to base64
print("Converting images to base64...")

images_base64 = {}

for idx, row in products_df.iterrows():
    image = row['image']  # HuggingFace datasets store images as PIL objects
    images_base64[idx] = image_to_base64(image)
    print(f"Converted product {idx}")

print(f"\n✓ Total images converted: {len(images_base64)}")

# %%
def create_product_listing_prompt(product_name, price, category, additional_info=None):
    """Create a prompt for generating a product listing description"""
    prompt = f"""You are an expert e-commerce copywriter. Analyze the product image and create a compelling product listing.
Product Information:
- Name: {product_name}
- Price: ${price:.2f}
- Category: {category}
{f'- Additional Info: {additional_info}' if additional_info else ''}

Please create a professional product listing that includes:
 
1. **Product Title** (catchy, SEO-friendly, 60 characters max)
2. **Product Description** (detailed, 150-200 words)
   - Highlight key features and benefits
   - Use persuasive language
   - Include relevant details visible in the image
3. **Key Features** (bullet points, 5-7 items)
4. **SEO Keywords** (comma-separated, 10-15 relevant keywords)

Format your response as JSON with the following structure:
{{
    "title": "Product title here",
    "description": "Full description here",
    "features": ["Feature 1", "Feature 2", ...],
    "keywords": "keyword1, keyword2, ..."
}}
 
Be specific about what you see in the image. Mention colors, materials, design elements, and any distinctive features."""
    
    return prompt
    
# Test prompt creation
test_prompt = create_product_listing_prompt(
    product_name="Wireless Bluetooth Headphones",
    price=79.99,
    category="Electronics",
    additional_info="Noise cancelling, 30-hour battery"
)
 
print("\n" + "="*50)
print("PROMPT TEMPLATE")
print("="*50)
print(test_prompt[:500] + "...")  # Show first 500 characters

def format_error(function_name, where, error, context=None, suggestion=None):
    return {
        "function": function_name,
        "where": where,
        "error_type": type(error).__name__,
        "message": str(error),
        "context": context,
        "suggestion": suggestion,
    }

# %%
import openai
import json

def call_vision_api(image_base64, prompt):
    """
    Call ChatGPT Vision API with image and prompt.
    """
    try:
        # Set up the OpenAI client
        client = openai.OpenAI(api_key=api_key)
    
        # Prepare and send the API request
        # model="gpt-4o" is the model that supports vision (seeing images)
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "user",
                    "content": [
                        # First part: the text prompt
                        {
                            "type": "text",
                            "text": prompt
                        },
                        # Second part: the image as base64
                        # data:image/jpeg;base64 tells the API the format
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_base64}"
                            }
                        }
                    ]
                }
            ],
            max_tokens=1000  # maximum length of the response
        )
         # Extract the text from the response
        raw_response = response.choices[0].message.content

    except Exception as e:
        raise RuntimeError(
            format_error(
                function_name="call_vision_api",
                where="OpenAI API request or response processing",
                error=e,
                context={"model": "gpt-4o-mini"},
                suggestion="Check API key, network connection, quota, and response format."
            )
        ) from e
    
    # Parse JSON output
    # the model sometimes wraps JSON in ```json ``` markdown blocks, so we clean those out before parsing
    try:
        clean_response = raw_response.replace('```json', '').replace('```', '').strip()
        parsed_response = json.loads(clean_response)
        return parsed_response
    except json.JSONDecodeError as e:
        # If JSON parsing fails, return the raw text instead of crashing
       raise ValueError(
            format_error(
                function_name="call_vision_api",
                where="JSON parsing",
                error=e,
                context={"raw_response": raw_response[:200]},
                suggestion="Make the model return strict JSON only."
            )
        ) from e
    


# Test with first product
print("Calling ChatGPT Vision API...")

test_row = products_df.iloc[0]
test_prompt = create_product_listing_prompt(
    product_name=test_row['productDisplayName'],
    price=29.99,
    category=test_row['masterCategory'],
    additional_info=f"{test_row['baseColour']}, {test_row['season']}, {test_row['gender']}"
)

# Call the API - no need to pass api_key anymore!
result = call_vision_api(
    image_base64=images_base64[test_row.name],
    prompt=test_prompt
)

# Verify the response
print("\n" + "="*50)
print("API RESPONSE")
print("="*50)

if isinstance(result, dict):
    print("✓ JSON parsed correctly!")
    for key, value in result.items():
        print(f"\n{key.upper()}:")
        print(value)
else:
    print("Raw response:")
    print(result)

# %%
import random

def get_price_by_category(category):
    """Generate a realistic price based on product category"""
    price_ranges = {
        "Apparel": (19.99, 89.99),
        "Footwear": (29.99, 149.99),
        "Accessories": (9.99, 59.99),
        "Sporting Goods": (24.99, 199.99),
        "Free Items": (0.00, 0.00)
    }
    
    # Get range for category, default to 19.99-99.99 if not found
    min_price, max_price = price_ranges.get(category, (19.99, 99.99))
    return round(random.uniform(min_price, max_price), 2)

def validate_product_row(row):
    required_fields = [
        "productDisplayName",
        "masterCategory",
        "baseColour",
        "season",
        "gender",
        "image",
    ]

    missing = [field for field in required_fields if not row.get(field)]
    if missing:
        raise ValueError(f"Invalid product data. Missing or empty fields: {missing}")


# %% [markdown]
# I didn't like the idea of setting a false fixed price so I came up with a price by category generator definition

# %%
import time

NUM_PRODUCTS = 20  

def process_product(idx, row):
    validate_product_row(row)
    price = get_price_by_category(row["masterCategory"])
    prompt = create_product_listing_prompt(
        product_name=row["productDisplayName"],
        price=price,
        category=row["masterCategory"],
        additional_info=f"{row['baseColour']}, {row['season']}, {row['gender']}"
    )

    listing = call_vision_api(
        image_base64=images_base64[row.name],
        prompt=prompt
    )

    if isinstance(listing, dict):
        return {
            "id": idx,
            "product_name": row["productDisplayName"],
            "category": row["masterCategory"],
            "price": price,
            "title": listing.get("title"),
            "description": listing.get("description"),
            "features": listing.get("features"),
            "keywords": listing.get("keywords"),
            "status": "success"
        }, None

def process_batch(products_df, num_products):
    results = []
    errors = []

    for idx, row in products_df.head(num_products).iterrows():
        try:
            result, error = process_product(idx, row)
            if result:
                results.append(result)
            if error:
                errors.append(error)
        except Exception as e:
            errors.append(
                format_error(
                    function_name="process_batch",
                    where=f"Processing product {idx}",
                    error=e,
                    context={
                        "product_name": row.get("productDisplayName", "Unknown"),
                        "category": row.get("masterCategory", "Unknown"),
                    },
                    suggestion="Check the row data and the upstream functions that build the prompt or call the API.",
                )
            )
    return results, errors

def save_results(results, errors):
    results_df = pd.DataFrame(results)
    errors_df = pd.DataFrame(errors)

    try:
        results_df.to_csv("generated_product_listings.csv", index=False)
        errors_df.to_csv("listing_errors.csv", index=False)
    except Exception as e:
        save_error = format_error(
            function_name="save_results",
            where="Writing CSV files",
            error=e,
            context={
                "results_file": "generated_product_listings.csv",
                "errors_file": "listing_errors.csv"
            },
            suggestion="Check file permissions and whether the output directory is writable."
        )
        errors.append(save_error)
        errors_df = pd.DataFrame(errors)
        print(save_error)

    return results_df, errors_df


def main():
    results, errors = process_batch(products_df, NUM_PRODUCTS)
    results_df, errors_df = save_results(results, errors)

    print("\nDone.")
    print(f"Successful listings: {len(results_df)}")
    print(f"Errors: {len(errors_df)}")

    print(results_df.head())
    print(errors_df.head())


def test_valid_data():
    print("\nRunning valid data test...")
    results, errors = process_batch(products_df, 2)
    print(f"Results: {len(results)}")
    print(f"Errors: {len(errors)}")


def test_invalid_json():
    print("\nRunning invalid JSON test...")
    try:
        bad_response = '{"title": "Missing closing brace"'
        json.loads(bad_response)
    except json.JSONDecodeError as e:
        print("Caught JSONDecodeError as expected")
        print(e)


def test_invalid_product_data():
    print("\nRunning invalid product test...")
    bad_row = pd.Series({
        "productDisplayName": None,
        "masterCategory": None,
        "baseColour": None,
        "season": None,
        "gender": None,
        "image": None,
    })

    try:
        process_product(0, bad_row)
    except Exception as e:
        print("Caught product error as expected")
        print(e)


def test_api_error():
    print("\nRunning API error test...")
    try:
        call_vision_api("invalid_base64", "test prompt")
    except Exception as e:
        print("Caught API error as expected")
        print(e)


def run_tests():
    test_valid_data()
    test_invalid_json()
    test_invalid_product_data()
    test_api_error()


if __name__ == "__main__":
    main()
    run_tests()