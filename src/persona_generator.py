import random

FIRST_NAMES = [
    "Aarav", "Diya", "Rohan", "Ananya", "Vikram", "Priya", "Karthik", "Meera",
    "Siddharth", "Neha", "Arjun", "Kavya", "Aditya", "Sneha", "Rahul", "Pooja",
    "Nikhil", "Shruti", "Varun", "Divya", "Harish", "Nandini", "Pranav", "Swathi",
]

CITIES = ["Chennai", "Bengaluru", "Mumbai", "Hyderabad", "Pune", "Delhi NCR", "Coimbatore"]

OCCUPATION_PROFILES = {
    "College Student": {
        "age_range": (18, 23),
        "income": "₹0 – ₹15k/mo (Allowance/Part-time)",
        "budget": "Low",
        "behavior": "Price conscious",
        "pain_points": ["Tight monthly budget", "Hidden subscription fees", "Slow mobile data"],
    },
    "Software Engineer": {
        "age_range": (23, 35),
        "income": "₹80k – ₹2L/mo",
        "budget": "High",
        "behavior": "Technology focused",
        "pain_points": ["Clunky UI/UX", "Lack of automation/AI", "Data privacy concerns"],
    },
    "Business Owner": {
        "age_range": (28, 55),
        "income": "₹1.5L+/mo",
        "budget": "High",
        "behavior": "Value focused",
        "pain_points": ["Wasted operational time", "Unreliable customer support", "Poor ROI"],
    },
    "Working Professional": {
        "age_range": (24, 42),
        "income": "₹45k – ₹1.2L/mo",
        "budget": "Medium",
        "behavior": "Convenience focused",
        "pain_points": ["Lack of free time", "Too many notifications", "Complex onboarding"],
    },
    "Homemaker": {
        "age_range": (26, 58),
        "income": "Household Managed",
        "budget": "Medium",
        "behavior": "Value focused",
        "pain_points": ["Complicated checkout flows", "Trust & refund reliability", "Language barriers"],
    },
}


def generate_persona() -> dict:
    occupation = random.choice(list(OCCUPATION_PROFILES.keys()))
    profile = OCCUPATION_PROFILES[occupation]
    age = random.randint(*profile["age_range"])

    persona = {
        "persona_id": f"P-{random.randint(1000, 9999)}",
        "name": f"{random.choice(FIRST_NAMES)} ({random.randint(10, 99)})",
        "age": age,
        "city": random.choice(CITIES),
        "occupation": occupation,
        "income_bracket": profile["income"],
        "budget": profile["budget"],
        "behavior": profile["behavior"],
        "device": random.choice(["Android (Mid-range)", "Android (Flagship)", "iOS", "Laptop + Mobile"]),
        "primary_pain_point": random.choice(profile["pain_points"]),
        "interest": random.choice(["Technology", "Shopping", "Education", "Finance", "Productivity"]),
    }
    return persona


def generate_behavior(persona: dict) -> dict:
    if "behavior" not in persona:
        persona["behavior"] = "Convenience focused"
    return persona


def generate_psychology() -> dict:
    return {
        "risk_taking": random.choice(["Low", "Medium", "High"]),
        "price_sensitivity": random.choice(["Low", "Medium", "High"]),
        "brand_loyalty": random.choice(["Low", "Medium", "High"]),
        "technology_adoption": random.choice(["Low", "Medium", "High"]),
    }
