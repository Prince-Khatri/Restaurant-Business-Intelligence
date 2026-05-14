import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

# ===================================
# PAGE CONFIG
# ===================================

st.set_page_config(
    page_title="Restaurant BI Dashboard",
    layout="wide"
)

# ===================================
# LOAD DATA
# ===================================

df = pd.read_csv("zomato.csv", encoding="latin-1")

model = joblib.load("model.pkl")

# ===================================
# TITLE
# ===================================

st.title("AI-Powered Restaurant Intelligence Dashboard")

st.markdown("---")

# ===================================
# KPI SECTION
# ===================================

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Restaurants",
    len(df)
)

col2.metric(
    "Average Rating",
    round(df['Aggregate rating'].mean(), 2)
)

col3.metric(
    "Average Votes",
    int(df['Votes'].mean())
)

col4.metric(
    "Cities",
    df['City'].nunique()
)

st.markdown("---")

# ===================================
# TOP CITIES
# ===================================

st.subheader("Top Restaurant Cities")

top_cities = (
    df['City']
    .value_counts()
    .head(10)
)

fig1 = px.bar(
    x=top_cities.index,
    y=top_cities.values,
    labels={
        'x':'City',
        'y':'Restaurants'
    },
    title="Top Cities"
)

st.plotly_chart(
    fig1,
    use_container_width=True
)

# ===================================
# ONLINE DELIVERY ANALYSIS
# ===================================

st.subheader("Delivery Impact on Ratings")

fig2 = px.box(
    df,
    x='Has Online delivery',
    y='Aggregate rating',
    color='Has Online delivery'
)

st.plotly_chart(
    fig2,
    use_container_width=True
)

# ===================================
# COST VS RATING
# ===================================

st.subheader("Cost vs Rating")

fig3 = px.scatter(
    df,
    x='Average Cost for two',
    y='Aggregate rating',
    size='Votes',
    color='Price range',
    hover_data=['Restaurant Name']
)

st.plotly_chart(
    fig3,
    use_container_width=True
)

# ===================================
# TOP CUISINES
# ===================================

st.subheader("Cuisine Analysis")

top_cuisine = (
    df['Cuisines']
    .str.split(',')
    .explode()
    .value_counts()
    .head(10)
)

fig4 = px.pie(
    values=top_cuisine.values,
    names=top_cuisine.index,
    title="Top Cuisines"
)

st.plotly_chart(
    fig4,
    use_container_width=True
)

# ===================================
# BUSINESS INSIGHTS
# ===================================

st.subheader("Business Insights")

st.success("""
1. Restaurants with online delivery generally have higher engagement.

2. Customer votes strongly correlate with ratings.

3. Multi-cuisine restaurants perform better.

4. Mid-range restaurants dominate the market.

5. Restaurant success varies significantly across cities.
""")

st.markdown("---")

# ===================================
# SIMPLE PREDICTION DEMO
# ===================================

st.subheader("Restaurant Rating Predictor")

avg_cost = st.slider(
    "Average Cost for Two",
    100,
    10000,
    1000
)

votes = st.slider(
    "Votes",
    0,
    5000,
    100
)

price_range = st.slider(
    "Price Range",
    1,
    4,
    2
)

delivery = st.selectbox(
    "Online Delivery",
    [0,1]
)

if st.button("Predict Rating"):

    sample = pd.DataFrame({
        'City':[0],
        'Average Cost for two':[avg_cost],
        'Currency':[0],
        'Has Table booking':[0],
        'Has Online delivery':[delivery],
        'Is delivering now':[0],
        'Price range':[price_range],
        'Votes':[votes],
        'Cuisine Count':[2],
        'Main Cuisine':[0]
    })

    pred = model.predict(sample)[0]

    st.success(f"Predicted Restaurant Rating: {pred:.2f}")