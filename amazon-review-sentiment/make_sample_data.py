"""Generates a synthetic demo dataset (data/reviews.csv) for smoke-testing the pipeline.
Replace it with a real Amazon reviews CSV for your actual project and report."""
import random
import pandas as pd

random.seed(42)
products = ["headphones", "phone case", "blender", "water bottle", "keyboard",
            "smartwatch", "backpack", "air fryer", "led lamp", "mouse", "charger", "shoe"]

pos_phrases = ["works perfectly", "really good quality", "highly recommend", "love it",
               "exceeded my expectations", "fast delivery", "great value for money",
               "very comfortable", "sturdy and well made", "battery lasts long",
               "easy to set up", "super happy with it", "looks even better in person",
               "would buy again", "excellent build", "does exactly what it says",
               "not bad at all", "no complaints, works great", "perfect gift",
               "impressive performance"]
neg_phrases = ["stopped working after a week", "very poor quality", "do not recommend",
               "complete waste of money", "broke on the first use", "not worth the price",
               "terrible customer service", "arrived damaged", "not happy at all",
               "does not work properly", "feels cheap and flimsy", "battery drains quickly",
               "nothing like the pictures", "returned it immediately", "very disappointing",
               "not good, very slow", "never buying again", "poor packaging and late delivery",
               "the buttons are hard to press", "awful experience overall"]
pos_openers = ["", "Honestly, ", "Five stars. ", "Bought this last month. ", "Update: "]
neg_openers = ["", "Honestly, ", "One star. ", "Bought this last month. ", "Update: "]
pos_closers = ["", " Thanks!", " 10/10.", " Will recommend.", ""]
neg_closers = ["", " Save your money.", " Refund please.", " Avoid.", ""]

rows = []
for _ in range(600):
    p = random.choice(products)
    if random.random() < 0.5:
        text = f"{random.choice(pos_openers)}The {p} {random.choice(pos_phrases)}.{random.choice(pos_closers)}"
        rows.append((text, random.choice([4, 5, 5])))
    else:
        text = f"{random.choice(neg_openers)}The {p} {random.choice(neg_phrases)}.{random.choice(neg_closers)}"
        rows.append((text, random.choice([1, 1, 2])))
    if random.random() < 0.05:  # a few neutral 3-star reviews, which the pipeline drops
        rows.append((f"The {p} is okay, nothing special.", 3))

pd.DataFrame(rows, columns=["review_text", "rating"]).sample(frac=1, random_state=42).to_csv(
    "data/reviews.csv", index=False)
print(f"Wrote {len(rows)} rows to data/reviews.csv")
