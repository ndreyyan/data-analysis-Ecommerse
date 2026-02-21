import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import seaborn as sns
import streamlit as st
from babel.numbers import format_currency

sns.set(style='dark')

def create_monthly_orders_df(df):
    monthly_order_df = df.resample(rule='ME', on='order_purchase_timestamp').agg({
        "order_id": "nunique",
        "price": "sum"
        })
    monthly_order_df.index = monthly_order_df.index.to_period('M')
    monthly_order_df = monthly_order_df.reset_index()
    monthly_order_df.rename(columns={
        "order_id": "order_count",
        "price": "revenue"
        }, inplace=True)

    return monthly_order_df

def create_city_order_df(df):
    df['revenue'] = df['price'] + df['freight_value']
    city_orders_df = (df.groupby('customer_city')['order_id']
        .nunique()
        .reset_index(name='order_count')
        .sort_values(by='order_count', ascending=False)
        )
    
    return city_orders_df

def create_revenue_df(df):
    city_revenue = (df.groupby('customer_city')['revenue']
    .sum()
    .reset_index()
    .sort_values(by='revenue', ascending=False)
    )

    return city_revenue

def create_rfm_df(df):
    rfm_df = df.groupby(by='customer_id', as_index=False).agg({
        "order_purchase_timestamp": "max",
        "order_id": "nunique",
        "price": "sum"
        })
    rfm_df.columns = ['customer_id', 'max_order_timestamp', 'frequency', 'monetary']
    rfm_df["max_order_timestamp"] = rfm_df["max_order_timestamp"].dt.date
    recent_date = df['order_purchase_timestamp'].dt.date.max()
    rfm_df["recency"] = rfm_df["max_order_timestamp"].apply(lambda x: (recent_date - x).days)
    rfm_df.drop("max_order_timestamp", axis=1, inplace=True)
    
    return rfm_df

# LOAD DATA
all_df = pd.read_csv('all_data.csv')
datetime_columns = ['order_purchase_timestamp','order_delivered_carrier_date']
all_df.sort_values(by='order_purchase_timestamp', inplace=True)
all_df.reset_index(inplace=True)

for col in datetime_columns:
    all_df[col] = pd.to_datetime(all_df[col])

# FILTER DATA
all_df['order_purchase_timestamp'] = pd.to_datetime(
    all_df['order_purchase_timestamp']
)

min_date = all_df['order_purchase_timestamp'].min()
max_date = all_df['order_purchase_timestamp'].max()

with st.sidebar:
    st.image('foto-formal.jpg')
    date_range = st.date_input(
        label='Time Frame',
        min_value=min_date,
        max_value=max_date,
        value=[min_date, max_date]
    )

if isinstance(date_range, (list, tuple)):
    if len(date_range) == 2:
        start_date = date_range[0]
        end_date = date_range[1]
    elif len(date_range) == 1:
        start_date = end_date = date_range[0]
else:
    start_date = end_date = date_range

start_date = pd.to_datetime(start_date)
end_date = pd.to_datetime(end_date)

main_df = all_df[(all_df['order_purchase_timestamp'] >= start_date) & 
            (all_df['order_purchase_timestamp'] <= end_date)]

# DATA FRAME
monthly_order_df = create_monthly_orders_df(main_df)
city_order_df = create_city_order_df(main_df)
city_revenue = create_revenue_df(main_df)
rfm_df = create_rfm_df(main_df)

# Tampilan daily orders
st.header('Insight Monthly Orders')
st.subheader('Monthly Orders')

col1,col2,col3 = st.columns(3)

with col1:
    total_orders = monthly_order_df.order_count.sum()
    st.metric('Total Orders', value=total_orders )

with col2:
    total_revenue = format_currency(monthly_order_df.revenue.sum(), "AUD", locale='es_CO') 
    st.metric("Total Revenue", value=total_revenue)


with col3:
    monthly_order_df['monthly_growth_pct'] = (monthly_order_df['revenue'].pct_change() * 100)
    monthly_order_df['monthly_growth_pct'].replace([np.inf, -np.inf],np.nan,inplace=True)
    avg_growth = monthly_order_df['monthly_growth_pct'].dropna().mean()
    if pd.notna(avg_growth):
        st.metric('Average Monthly Growth', f'{avg_growth:.2f}%')
    else:
        st.metric('Average Monthly Growth','None' )

# PLOTTING
monthly_order_df['order_purchase_timestamp'] = \
    monthly_order_df['order_purchase_timestamp'].dt.to_timestamp()
fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(
    monthly_order_df['order_purchase_timestamp'],
    monthly_order_df['order_count'],
    marker='o',
    linewidth=1
)
ax.set_title('Monthly Orders', fontsize=18)
ax.set_xlabel('Month', fontsize=12)
ax.set_ylabel("Number of Orders", fontsize=12)
ax.tick_params(axis="x", rotation=45)
ax.xaxis.set_major_formatter(mdates.DateFormatter('%B %Y'))
ax.grid(True, linestyle="--", alpha=0.2)
plt.tight_layout()
st.pyplot(fig)

# Demografi Customer
st.subheader("Customer Demographics")

col1, col2, col3 = st.columns(3)

city_orders = (main_df.groupby('customer_city')['order_id'].nunique().reset_index(name='order_count').sort_values(by="order_count", ascending=False)
)

if main_df.empty:
    st.warning("No data available for selected date range.")
    st.stop()

with col1:
    top_city = city_orders.iloc[0]
    st.metric('Top City', value=top_city['customer_city'])

with col2:
    top_city = city_orders.iloc[0]
    st.metric('Total Orders',value=top_city['order_count'])

with col3:
    total_revenue = city_revenue['revenue'].sum()
    top3 = city_revenue['revenue'].head(3)
    top3_revenue = top3.sum()
    contri_pct = (top3_revenue / total_revenue) * 100
    st.metric('Top 3 contribution',f'{round(contri_pct,2)}%')

fig, ax = plt.subplots(figsize=(30, 14))
sns.barplot(
    x='order_count',
    y='customer_city',
    data=city_orders.head(3).sort_values(by='order_count', ascending=False),
    ax=ax
)
ax.set_title('Number of Customer by city', loc="center", fontsize=50)
ax.set_ylabel('Order Count')
ax.set_xlabel('City')
ax.tick_params(axis='x', labelsize=20)
ax.tick_params(axis='y', labelsize=20)
st.pyplot(fig)


# RFM PARAMETERS
st.subheader("Best Customer Based on RFM Parameters")

col1, col2, col3 = st.columns(3)

with col1:
    avg_recency = round(rfm_df.recency.mean(), 1)
    st.metric("Average Recency (days)", value=avg_recency)

with col2:
    avg_frequency = round(rfm_df.frequency.mean(), 2)
    st.metric("Average Frequency", value=avg_frequency)

with col3:
    avg_frequency = format_currency(rfm_df.monetary.mean(), "AUD", locale='es_CO') 
    st.metric("Average Monetary", value=avg_frequency)



fig, ax = plt.subplots(nrows=1, ncols=3, figsize=(30, 6))
color = "#72BCD4"


sns.barplot(
    y="recency",
    x="customer_id",
    data=rfm_df.sort_values(by="recency", ascending=False).head(5),
    color=color,
    ax=ax[0]
)
ax[0].set_title("Top 5 Customers by Recency (days)", fontsize=16)
ax[0].tick_params(axis='x', rotation=45)

sns.barplot(
    y="frequency",
    x="customer_id",
    data=rfm_df.sort_values(by="frequency", ascending=False).head(5),
    color=color,
    ax=ax[1]
)
ax[1].set_title("Top 5 Customers by Frequency", fontsize=16)
ax[1].tick_params(axis='x', rotation=45)

sns.barplot(
    y="monetary",
    x="customer_id",
    data=rfm_df.sort_values(by="monetary", ascending=False).head(5),
    color=color,
    ax=ax[2]
)
ax[2].set_title("Top 5 Customers by Monetary", fontsize=16)
ax[2].tick_params(axis='x', rotation=45)

plt.suptitle(
    "Best Customers Based on RFM Parameters (Customer ID)",
    fontsize=20
)

plt.tight_layout()
st.pyplot(fig)

st.caption('Andrean Dicoding')