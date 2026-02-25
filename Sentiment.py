import yfinance as yf
import matplotlib.pyplot as plt
import requests
from transformers import pipeline
import pandas as pd

# stock data

stock = yf.Ticker("AAPL")
data = stock.history(period="1mo")

plt.plot(data.index, data["Close"])
plt.title("Apple Stock prices - last month")
plt.xlabel("Data")
plt.ylabel("Price (USD)")
plt.xticks(rotation=45)
plt.show()

# news headlines

api_key = "c6133800bc0945e4a8c5abbcc18e1438"
url = f"https://newsapi.org/v2/everything?q=Apple&language=en&apiKey={api_key}"

response = requests.get(url)
news = response.json()

# load ai sentiment model

sentiment_model = pipeline("sentiment-analysis", model="ProsusAI/finbert")

# run headlines in model and store in a list

news_data = []

for article in news["articles"][:10]:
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
print(news_df)
