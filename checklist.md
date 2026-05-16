## Refactoring Checklist
 
### Issues Found:

- [ ] this part does too much (batch loop):
for idx, row in products_df.head(NUM_PRODUCTS).iterrows():
    price = get_price_by_category(row['masterCategory'])
    try:
        print(f"Processing product {idx}...")

        prompt = create_product_listing_prompt(
            product_name=row["productDisplayName"],
            price=price,
            category=row["masterCategory"],
            additional_info=f"{row['baseColour']}, {row['season']}, {row['gender']}"
        )

        listing = call_vision_api(
            image=row["image"],
            prompt=prompt
        )

        if isinstance(listing, dict):
            results.append({
                "id": idx,
                "product_name": row["productDisplayName"],
                "category": row["masterCategory"],
                "price": price,
                "title": listing.get("title"),
                "description": listing.get("description"),
                "features": listing.get("features"),
                "keywords": listing.get("keywords"),
                "status": "success"
            })
        else:
            errors.append({
                "id": idx,
                "product_name": row["productDisplayName"],
                "error": "Response was not valid JSON",
                "raw_response": listing
            })

        time.sleep(1)  # small pause to avoid hammering the API

    except Exception as e:
        print(f"Error on product {idx}: {e}")
        errors.append({
            "id": idx,
            "product_name": row.get("productDisplayName", "Unknown"),
            "error": str(e)
        })
price generation, prompt creation, API calling, JSON validation, error collection, and throttling.

- [ ] Error handling missing in function `def call_vision_api`
It only handles json.JSONDecodeError at the end, but it does not handle API failures, network issues, empty responses, or missing credentials gracefully.

- [ ] Code repeated in functions `def image_to_base64` and `def call_vision_api` (could be helper function)
it converts images to base64 in advance in one place, then convert them again inside call_vision_api

- [ ] Hardcoded prompt in function `def create_product_listing_prompt`

- [ ] No error message when file not found: No local file loading.

- [ ] Validation errors caught but not shown: in the batch loop, invalid JSON responses are appended to errors, but only summarized at the end:
else:
            errors.append({
                "id": idx,
                "product_name": row["productDisplayName"],
                "error": "Response was not valid JSON",
                "raw_response": listing
            })
 
### Priority:
1. Add proper error handling around API calls and dataset loading.
2. Split the main loop into smaller helper functions.
3. Externalize the hardcoded prompt template.