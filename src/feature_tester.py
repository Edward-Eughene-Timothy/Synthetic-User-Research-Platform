import random

features = [
    'free delivery',
    'cash on delivery',
    'AI recommendations'
]

def test_features():

    results = []

    for feature in features:

        rating = random.randint(1, 5)

        results.append({
            'feature': feature,
            'rating': rating
        })

    return results


def simulate_journey(persona):
  journey=[
      "Open Application",
      "Search Product",
      "Compare Prices",
      "Add to Cart",
      "Check out",
      "payment",
      "receive product"
  ]
  if persona["behavior"]== "Price Conscious":
    journey.insert(2,"Check Discounts")
  elif persona["behavior"]=="Quality Focused":
    journey.insert(2,"Check Product Reviews")
  return journey

if __name__ == "__main__":
    print(test_features())
    print(simulate_journey())
