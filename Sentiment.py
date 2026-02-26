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

# Source 1 - NewsAPI
newsapi_key = "c6133800bc0945e4a8c5abbcc18e1438"

for page in range(1, 11):
    url = f"https://newsapi.org/v2/everything?q=Apple&language=en&pageSize=10&page={page}&apiKey={newsapi_key}"
    response = requests.get(url)
    news_data = response.json()

    if "articles" not in news_data:
        break

    for article in news_data["articles"]:
        all_articles.append({
            "title": article["title"],
            "date": article["publishedAt"][:10],
            "source": "newsapi"
        })

# Source 2 - NewsData.io
newsdata_key = "pub_34dd45fc6e104bd086160cb9dcdc6294"

url = f"https://newsdata.io/api/1/news?q=Apple&language=en&category=business,technology&apikey={newsdata_key}"
response = requests.get(url)
news_data = response.json()

for article in news_data.get("results", []):
    if article.get("title"):
        all_articles.append({
            "title": article["title"],
            "date": article["pubDate"][:10],
            "source": "newsdata"
        })

# remove duplicates by title
seen = set()
unique_articles = []
for a in all_articles:
    if a["title"] not in seen:
        seen.add(a["title"])
        unique_articles.append(a)

all_articles = unique_articles
print(f"Fetched {len(all_articles)} unique articles")
print(pd.Series([a['source'] for a in all_articles]).value_counts())


# load ai sentiment model
sentiment_model = pipeline("sentiment-analysis", model="ProsusAI/finbert")

# run headlines in model and store in a list
news_data = []

for article in all_articles:
    title = article["title"]
    date = article["date"]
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

# filter irrelavant headlines out
apple_keywords = [
    "apple", "iphone", "ipad", "mac", "macbook", "airpods",
    "apple watch", "siri", "tim cook", "app store", "ios",
    "macos", "vision pro", "airtag"
]

def is_relevant(title):
    title_lower = title.lower()
    return any(keyword in title_lower for keyword in apple_keywords)

news_df = news_df[news_df["title"].apply(is_relevant)].reset_index(drop=True)
print(f"Relevant headlines after filtering: {len(news_df)}")
print(f"Sentiment breakdown after filter:\n{news_df['sentiment'].value_counts()}")

# downwieght apple lawsuits 
lawsuit_keywords = ["sues", "sued", "lawsuit", "suing", "court", "legal"]

def adjusted_sentiment(row):
    title_lower = row["title"].lower()
    if any(word in title_lower for word in lawsuit_keywords):
        return "neutral"  # treat lawsuit headlines as neutral
    return row["sentiment"]

news_df["sentiment"] = news_df.apply(adjusted_sentiment, axis=1)

#pull stock data and test correlation to headlines
stock_data = data[["Close", "Volume"]].copy()
stock_data.index = stock_data.index.tz_convert(None)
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

# contect to stock data 
stock_data["volume_change"] = stock_data["Volume"].pct_change(fill_method=None)
stock_data["volatility"] = stock_data["Close"].rolling(5).std()
stock_data["price_trend"] = stock_data["Close"].rolling(5).mean()

news_df["volume_change"] = news_df["date"].map(stock_data["volume_change"])
news_df["volatility"] = news_df["date"].map(stock_data["volatility"])
news_df["price_trend"] = news_df["date"].map(stock_data["price_trend"])

def combined_signal(row):
    if pd.isna(row["volatility"]) or pd.isna(row["volume_change"]):
        return None
    
    volatility_penalty = 1 - (row["volatility"] / stock_data["volatility"].max())
    volume_boost = 1 + max(row["volume_change"], 0)
    
    return row["score"] * volatility_penalty * volume_boost

news_df["combined_signal"] = news_df.apply(combined_signal, axis=1)

# rescore with high confidence 
high_confidence = news_df[(news_df["correct"].notna()) & (news_df["combined_signal"] > 0.3)]
if len(high_confidence) > 0:
    hc_hit_rate = high_confidence["correct"].sum() / len(high_confidence)
    print(f"\nHigh-confidence hit rate: {hc_hit_rate:.0%} ({int(high_confidence['correct'].sum())}/{len(high_confidence)} correct)")
    print(high_confidence[["date", "sentiment", "score", "combined_signal", "next_day_change", "correct"]])
else:
    print("No high confidence predictions found, try lowering the threshold")

print(f"\nFull market context table:")  # noqa: F541
print(news_df[["date", "sentiment", "score", "volume_change", "volatility", "price_trend", "combined_signal"]].dropna())


# add 3-day change to stock_data
stock_data["three_day_change"] = stock_data["Close"].shift(-3) - stock_data["Close"]
news_df["three_day_change"] = news_df["date"].map(stock_data["three_day_change"])

# rescore using 3-day window
def is_correct_3day(sentiment, change):
    if pd.isna(change):
        return None
    if sentiment == "negative" and change < 0:
        return True
    if sentiment == "positive" and change > 0:
        return True
    if sentiment == "neutral":
        return None
    return False

news_df["correct_3day"] = news_df.apply(lambda row: is_correct_3day(row["sentiment"], row["three_day_change"]), axis=1)

testable_3day = news_df[news_df["correct_3day"].notna()]
hit_rate_3day = testable_3day["correct_3day"].sum() / len(testable_3day)
print(f"FinBERT 3-day hit rate: {hit_rate_3day:.0%} ({int(testable_3day['correct_3day'].sum())}/{len(testable_3day)} correct)")
print(testable_3day[["date", "title", "sentiment", "next_day_change", "three_day_change", "correct_3day"]])