import yfinance as yf
import matplotlib.pyplot as plt
import requests
from transformers import pipeline
import pandas as pd

# stock data (test)

stock = yf.Ticker("AAPL")
data = stock.history(start="2025-12-01", end="2026-02-28")

plt.plot(data.index, data["Close"])
plt.title("Apple Stock prices - last month")
plt.xlabel("Data")
plt.ylabel("Price (USD)")
plt.xticks(rotation=45)
# plt.show()

# news headlines

all_articles = []

api_key = "c6133800bc0945e4a8c5abbcc18e1438"

for page in range(1, 11):
    url = f"https://newsapi.org/v2/everything?q=Apple&language=en&pageSize=10&page={page}&apiKey={api_key}"
    response = requests.get(url)
    news_data = response.json()

    if "articles" not in news_data:
        break

    all_articles.extend(news_data["articles"])

print(f"Fetched {len(all_articles)} articles")

# load ai sentiment model

sentiment_model = pipeline("sentiment-analysis", model="ProsusAI/finbert")

# run headlines in model and store in a list

news_data = []

for article in all_articles:
    title = article["title"]
    date = article["publishedAt"][:10]
    result = sentiment_model(title)[0]

    news_data.append({
        "date": date,
        "title": title,
        "sentiment": result["label"],
        "score": result["score"]
    })

# convert to pandas dataframe

news_df = pd.DataFrame(news_data)
print(f"Sentiment breakdown:\n{news_df['sentiment'].value_counts()}")

#pull stock data and test correlation to headlines

stock_data = data[["Close"]].copy()
stock_data.index = stock_data.index.tz_localize(None)
stock_data.index = pd.to_datetime(stock_data.index).normalize()

news_df["date"] = pd.to_datetime(news_df["date"])
news_df["stock_close"] = news_df["date"].map(stock_data["Close"])

stock_data["next_day_change"] = stock_data["Close"].shift(-1) - stock_data["Close"]
news_df["next_day_change"] = news_df["date"].map(stock_data["next_day_change"])

print(news_df[["date", "sentiment", "score", "stock_close", "next_day_change"]])

# score finbert performance

def is_correct(sentiment, change):
    if pd.isna(change):
        return None
    if sentiment == "negative" and change < 0:
        return True
    if sentiment == "positive" and change > 0:
        return True
    if sentiment == "neutral":
        return None
    return False 

news_df["correct"] = news_df.apply(lambda row: is_correct(row["sentiment"], row["next_day_change"]), axis=1)

testable = news_df[news_df["correct"].notna()]
hit_rate = testable["correct"].sum() / len(testable)
print(f"FinBERT hit rate: {hit_rate:.0%} ({int(testable['correct'].sum())}/{len(testable)} correct)")
print(testable[["date", "title", "sentiment", "next_day_change", "correct"]])