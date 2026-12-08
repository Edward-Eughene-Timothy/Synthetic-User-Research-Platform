import random

DEFAULT_FEATURES = ["free delivery", "cash on delivery", "AI recommendations"]


def test_features(feature_list=None, persona=None):
    target_features = feature_list if feature_list else DEFAULT_FEATURES
    behavior = (persona or {}).get("behavior", "").lower()
    results = []

    for feature in target_features:
        f_low = feature.lower()
        # Bias ratings realistically based on persona behavior
        if behavior == "price conscious" and any(k in f_low for k in ["free", "discount", "cod", "cash"]):
            rating = random.randint(4, 5)
        elif behavior == "technology focused" and any(k in f_low for k in ["ai", "smart", "auto", "analytics"]):
            rating = random.randint(4, 5)
        elif behavior == "price conscious" and any(k in f_low for k in ["premium", "pro", "paid"]):
            rating = random.randint(1, 3)
        else:
            rating = random.randint(2, 5)

        results.append({"feature": feature, "rating": rating})

    return results


def simulate_journey(persona):
    journey = [
        "Discover App",
        "Browse Catalog",
        "Compare Options",
        "Add to Cart",
        "Checkout",
        "Payment",
        "Post-Purchase Support",
    ]
    behavior = persona.get("behavior", "").lower()
    if behavior == "price conscious":
        journey.insert(2, "Apply Promo / Check Discounts")
    elif behavior == "value focused":
        journey.insert(2, "Read Verified Reviews")
    elif behavior == "technology focused":
        journey.insert(2, "Test AI Recommendations")
    return journey
