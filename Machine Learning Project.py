# house_price_prediction.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

def create_sample_data():
    # داده‌ی نمونه برای تمرین
    data = {
        "Area": [800, 1000, 1200, 1500, 1800, 2000, 2200, 2500, 2700, 3000],
        "Rooms": [2, 2, 3, 3, 3, 4, 4, 4, 5, 5],
        "Price": [100000, 120000, 150000, 180000, 210000, 250000, 275000, 300000, 320000, 350000]
    }
    df = pd.DataFrame(data)
    df.to_csv("house_data.csv", index=False)
    return df

def train_model(df):
    X = df[["Area", "Rooms"]]
    y = df["Price"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("✅ مدل آموزش داده شد.")
    print(f"📉 خطای میانگین مطلق: {mean_absolute_error(y_test, predictions):.2f}")
    print(f"📊 دقت مدل (R²): {r2_score(y_test, predictions):.2f}")

    return model

def predict_new(model):
    print("\n🏠 پیش‌بینی قیمت خانه جدید:")
    area = float(input("مساحت خانه (مترمربع): "))
    rooms = int(input("تعداد اتاق‌ها: "))
    predicted = model.predict([[area, rooms]])[0]
    print(f"💰 قیمت تقریبی: {predicted:,.0f} تومان")

def main():
    print("🤖 پیش‌بینی قیمت خانه با Python و Scikit-learn")
    df = create_sample_data()
    model = train_model(df)
    predict_new(model)

if __name__ == "__main__":
    main()
