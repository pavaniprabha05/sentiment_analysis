import pandas as pd
from utils import clean_text
from aspect_extractor import extract_aspects

# Load dataset
df = pd.read_csv("data/Amazon_Reviews.csv")

# Reduce size (IMPORTANT)
df = df.sample(5000)

# Convert rating → sentiment
def convert_sentiment(rating):
    if rating <= 2:
        return 0
    elif rating == 3:
        return 1
    else:
        return 2

df['sentiment'] = df['overall'].apply(convert_sentiment)

# Clean text
df['clean_text'] = df['reviewText'].apply(clean_text)

# Create ABSA dataset
absa_data = []

for _, row in df.iterrows():
    text = row['clean_text']
    sentiment = row['sentiment']

    aspects = extract_aspects(text)

    for aspect in aspects:
        absa_data.append({
            "text": text,
            "aspect": aspect,
            "label": sentiment
        })

absa_df = pd.DataFrame(absa_data)

# Save
absa_df.to_csv("data/absa_dataset.csv", index=False)

print("✅ ABSA dataset created")