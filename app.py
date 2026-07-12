
import warnings                                    # used to silence noisy library warnings in the UI
warnings.filterwarnings("ignore")                   # hide warnings so the dashboard console/log stays clean

import numpy as np                                  # numerical operations (means, sqrt, arrays) for metrics
import pandas as pd                                 # dataframes, datetime handling, groupby/aggregation
import streamlit as st                               # the web app framework itself (widgets, layout, caching)
import plotly.express as px                          # quick high-level charts (bar, line, scatter)
import plotly.graph_objects as go                    # lower-level charts where we need multiple traces on one figure

st.set_page_config(page_title="Sales Forecasting & Demand Intelligence", layout="wide")  # browser tab title + wide layout


# Data loading & feature engineering 

@st.cache_data                                       # cache the result so re-runs (widget clicks) don't re-read the CSV
def load_data():
    df = pd.read_csv("train.csv", encoding="utf-8-sig")          # load raw Superstore data, utf-8-sig strips the BOM char
    df["Order Date"] = pd.to_datetime(df["Order Date"], format="%d-%m-%Y")  # parse text date into real datetime
    df["Ship Date"] = pd.to_datetime(df["Ship Date"], format="%d-%m-%Y")    # same for ship date
    df["Year"] = df["Order Date"].dt.year               # extract year for yearly aggregations
    df["Month"] = df["Order Date"].dt.month              # extract month number (1-12) for seasonality features
    df["Quarter"] = df["Order Date"].dt.quarter           # extract quarter (1-4) in case it's needed downstream
    return df                                            # hand back the enriched dataframe


def make_features(series):
    # series: a monthly-indexed pandas Series of Sales values -> builds an ML-ready feature table
    d = pd.DataFrame({"y": series})                       # wrap the series in a dataframe, target column named "y"
    d["month"] = d.index.month                            # calendar month as a feature (captures seasonality)
    d["quarter"] = d.index.quarter                        # calendar quarter as a feature
    d["lag1"] = d["y"].shift(1)                            # sales from 1 month ago
    d["lag2"] = d["y"].shift(2)                            # sales from 2 months ago
    d["lag3"] = d["y"].shift(3)                            # sales from 3 months ago
    d["roll3"] = d["y"].shift(1).rolling(3).mean()          # 3-month moving average, using only past months (shift(1) avoids leakage)
    season_map = lambda m: 0 if m in [12, 1, 2] else (1 if m in [3, 4, 5] else (2 if m in [6, 7, 8] else 3))  # bucket month into a season id
    d["season"] = d["month"].apply(season_map)              # apply the season bucketing to every row
    return d                                                # return the feature table (still has NaNs in the first 3 rows from lagging)


FEAT_COLS = ["month", "quarter", "lag1", "lag2", "lag3", "roll3", "season"]  # the exact column order XGBoost will be trained/predicted on


@st.cache_data                                             # cache per (series, periods) combo so switching pages doesn't retrain needlessly
def xgb_forecast(series, periods, _seed=42):
    import xgboost as xgb                                   # imported lazily so app startup is faster if this page isn't visited

    series = series.asfreq("MS").fillna(0)                   # force monthly-start frequency, fill any gap months with 0 sales
    train = series.iloc[:-periods] if len(series) > periods + 6 else series  # hold out the last `periods` months if we have enough history to backtest
    feat = make_features(series).dropna()                     # build features on the full series, drop rows with NaN lags
    feat_train = feat.loc[feat.index.isin(train.index)] if len(train) < len(series) else feat  # keep only the training-window rows for fitting

    model = xgb.XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.08, random_state=42)  # same hyperparameters used in the notebook
    model.fit(feat_train[FEAT_COLS], feat_train["y"])          # fit the backtest model on the training slice only

    # backtest on the held-out tail to report MAE/RMSE
    mae = rmse = None                                          # default to None in case there isn't enough data to backtest
    if len(train) < len(series):                                # only backtest if we actually held out real future months
        test = series.iloc[-periods:]                            # the true actual values for the held-out months
        history = list(train.values)                             # rolling history list we'll append predictions to (walk-forward)
        last_date = train.index[-1]                              # last known training month, forecasts start the month after this
        bt_preds = []                                             # collects the backtest predictions
        for i in range(periods):                                  # step forward one month at a time
            cur = last_date + pd.DateOffset(months=i + 1)           # the calendar date being predicted
            lag1, lag2, lag3 = history[-1], history[-2], history[-3]  # pull the 3 most recent known/predicted values as lags
            roll3 = np.mean(history[-3:])                            # 3-month rolling average of recent history
            season_ = 0 if cur.month in [12, 1, 2] else (1 if cur.month in [3, 4, 5] else (2 if cur.month in [6, 7, 8] else 3))  # season bucket for this month
            X = pd.DataFrame([{"month": cur.month, "quarter": cur.quarter, "lag1": lag1, "lag2": lag2,
                                "lag3": lag3, "roll3": roll3, "season": season_}])  # single-row feature frame matching FEAT_COLS
            p = float(model.predict(X[FEAT_COLS])[0])                # predict this month's sales
            bt_preds.append(p)                                       # store the prediction
            history.append(p)                                        # feed the prediction back in as if it were real, for the next month's lags
        mae = float(np.mean(np.abs(test.values - np.array(bt_preds))))       # mean absolute error vs actual held-out values
        rmse = float(np.sqrt(np.mean((test.values - np.array(bt_preds)) ** 2)))  # root mean squared error vs actual held-out values

    # forecast forward from the FULL series
    model_full = xgb.XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.08, random_state=42)  # a second model trained on ALL known data
    feat_full = make_features(series).dropna()                  # features built on the complete series (no holdout this time)
    model_full.fit(feat_full[FEAT_COLS], feat_full["y"])          # fit on everything we know, to forecast genuinely unseen future months
    history = list(series.values)                                # rolling history starts as the full actual series
    last_date = series.index[-1]                                 # the most recent real month in the data
    preds, dates = [], []                                         # will hold the real future forecast values and their dates
    for i in range(periods):                                      # walk forward the requested number of months
        cur = last_date + pd.DateOffset(months=i + 1)               # next calendar month to predict
        lag1, lag2, lag3 = history[-1], history[-2], history[-3]     # most recent 3 values (real or already-forecasted)
        roll3 = np.mean(history[-3:])                                # rolling 3-month average
        season_ = 0 if cur.month in [12, 1, 2] else (1 if cur.month in [3, 4, 5] else (2 if cur.month in [6, 7, 8] else 3))  # season bucket
        X = pd.DataFrame([{"month": cur.month, "quarter": cur.quarter, "lag1": lag1, "lag2": lag2,
                            "lag3": lag3, "roll3": roll3, "season": season_}])  # feature row for this future month
        p = float(model_full.predict(X[FEAT_COLS])[0])               # predict sales for this month
        preds.append(p)                                              # store the forecast value
        dates.append(cur)                                            # store the matching date
        history.append(p)                                            # append so the next iteration's lags include this forecast

    return dates, preds, mae, rmse                                  # hand back forecast dates/values plus backtest accuracy (or None, None)


@st.cache_data                                                       # cache anomaly detection so it's not recomputed on every widget change
def compute_anomalies(df):
    from sklearn.ensemble import IsolationForest                      # lazy import, only needed on the Anomaly Report page

    weekly = df.groupby(pd.Grouper(key="Order Date", freq="W"))["Sales"].sum().asfreq("W").fillna(0)  # aggregate to weekly totals, fill gap weeks with 0
    wdf = weekly.reset_index()                                        # turn the Series into a two-column dataframe
    wdf.columns = ["Week", "Sales"]                                   # name the columns clearly

    iso = IsolationForest(contamination=0.06, random_state=42)         # expect ~6% of weeks to be anomalous, matches the notebook setting
    wdf["iso_anomaly"] = iso.fit_predict(wdf[["Sales"]])                # -1 marks an anomaly, 1 marks normal

    wdf["roll_mean"] = wdf["Sales"].rolling(6, center=True, min_periods=3).mean()  # local 6-week rolling average (centered)
    wdf["roll_std"] = wdf["Sales"].rolling(6, center=True, min_periods=3).std()    # local 6-week rolling standard deviation
    wdf["zscore"] = (wdf["Sales"] - wdf["roll_mean"]) / wdf["roll_std"]             # how many local std-devs each week is from its local mean
    wdf["z_anomaly"] = wdf["zscore"].abs() > 2                                        # flag weeks more than 2 std-devs away as anomalies
    return wdf                                                        # return the full weekly table with both anomaly flags


@st.cache_data                                                        # cache clustering results (K-Means + PCA are deterministic given the data)
def compute_clusters(df):
    from sklearn.preprocessing import StandardScaler                   # scales features so no single feature dominates distance calculations
    from sklearn.cluster import KMeans                                  # the clustering algorithm itself
    from sklearn.decomposition import PCA                               # reduces 4 features down to 2 dimensions for plotting

    sub_month = df.groupby(["Sub-Category", pd.Grouper(key="Order Date", freq="MS")])["Sales"].sum().reset_index()  # monthly sales per sub-category
    rows = []                                                            # will collect one summary row per sub-category
    for sub, g in sub_month.groupby("Sub-Category"):                     # loop over each of the 17 sub-categories
        g = g.set_index("Order Date").asfreq("MS").fillna(0)["Sales"]      # reindex to a full monthly series, fill missing months with 0
        total_vol = g.sum()                                                # total sales volume feature
        yearly = g.groupby(g.index.year).sum()                             # sales summed by year, used for growth rate
        growth = (yearly.iloc[-1] - yearly.iloc[0]) / yearly.iloc[0] if len(yearly) >= 2 and yearly.iloc[0] != 0 else 0  # year-over-year growth, first vs last year
        volatility = g.std()                                               # standard deviation of monthly sales = volatility feature
        sub_orders = df[df["Sub-Category"] == sub]                         # raw order-level rows for this sub-category
        avg_order_val = sub_orders["Sales"].sum() / len(sub_orders)          # average sale amount per order
        rows.append({"Sub-Category": sub, "TotalVolume": total_vol, "GrowthRate": growth,
                      "Volatility": volatility, "AvgOrderValue": avg_order_val})  # store this sub-category's feature row
    feat_df = pd.DataFrame(rows)                                           # combine all sub-category rows into one dataframe

    X = feat_df[["TotalVolume", "GrowthRate", "Volatility", "AvgOrderValue"]].values  # the 4 numeric features used for clustering
    X_scaled = StandardScaler().fit_transform(X)                            # standardize (mean 0, std 1) so K-Means isn't dominated by volume's large scale
    km = KMeans(n_clusters=4, random_state=42, n_init=10)                     # 4 clusters, matching the 4 business-meaningful labels
    feat_df["Cluster"] = km.fit_predict(X_scaled)                             # assign each sub-category to a cluster id (0-3)

    profile = feat_df.groupby("Cluster")[["TotalVolume", "GrowthRate", "Volatility", "AvgOrderValue"]].mean()  # average feature values per cluster
    vol_med, growth_med, volat_med = profile["TotalVolume"].median(), profile["GrowthRate"].median(), profile["Volatility"].median()  # cluster-level medians used as thresholds

    def label_cluster(row):
        # turns a cluster's average feature profile into a human-readable business label
        if row["GrowthRate"] >= 2.0:                                          # very high growth clusters get labeled first (most actionable signal)
            return "Growing Demand"
        if row["GrowthRate"] < 0:                                             # negative average growth = shrinking cluster
            return "Declining Demand"
        if row["TotalVolume"] >= vol_med and row["Volatility"] < volat_med:     # high volume, low volatility = the "safe" cluster
            return "High Volume, Stable Demand"
        if row["TotalVolume"] < vol_med and row["Volatility"] >= volat_med:     # low volume, high volatility = the "risky" cluster
            return "Low Volume, High Volatility"
        if row["GrowthRate"] >= growth_med:                                    # fallback: above-median growth still counts as growing
            return "Growing Demand"
        return "High Volume, Stable Demand" if row["TotalVolume"] >= vol_med else "Low Volume, High Volatility"  # final fallback based on volume alone

    profile["Label"] = profile.apply(label_cluster, axis=1)                    # apply the labeling function to every cluster's profile row
    label_map = profile["Label"].to_dict()                                     # cluster id -> label lookup dictionary
    feat_df["ClusterLabel"] = feat_df["Cluster"].map(label_map)                 # attach the readable label back onto each sub-category

    pca = PCA(n_components=2)                                                  # reduce the 4 scaled features to 2 dimensions
    pcs = pca.fit_transform(X_scaled)                                          # compute the 2D projection for plotting
    feat_df["PC1"], feat_df["PC2"] = pcs[:, 0], pcs[:, 1]                        # store the 2 principal component coordinates
    return feat_df                                                            # return the full per-sub-category table with clusters + PCA coords


df = load_data()                                                              # load and prep the dataset once at app startup

st.sidebar.title("📦 Sales Intelligence")                                      # sidebar header shown on every page
page = st.sidebar.radio("Navigate", ["Sales Overview", "Forecast Explorer", "Anomaly Report", "Product Demand Segments"])  # page selector

# ----------------------------------------------------------------------
# PAGE 1 — Sales Overview
# ----------------------------------------------------------------------
if page == "Sales Overview":                                                  # render this block only when Page 1 is selected
    st.title("Sales Overview Dashboard")                                       # page heading

    c1, c2, c3 = st.columns(3)                                                 # three side-by-side metric boxes
    c1.metric("Total Sales", f"${df['Sales'].sum():,.0f}")                      # total revenue across the whole dataset
    c2.metric("Total Orders", f"{df['Order ID'].nunique():,}")                   # count of unique orders (not rows, since one order can have many line items)
    c3.metric("Date Range", f"{df['Order Date'].min().date()} → {df['Order Date'].max().date()}")  # earliest to latest order date

    yearly = df.groupby("Year")["Sales"].sum().reset_index()                    # total sales per calendar year
    fig = px.bar(yearly, x="Year", y="Sales", title="Total Sales by Year", text_auto=".2s")  # bar chart, text_auto shows value labels on bars
    st.plotly_chart(fig, use_container_width=True)                              # render the bar chart, stretched to the page width

    monthly = df.groupby(pd.Grouper(key="Order Date", freq="MS"))["Sales"].sum().reset_index()  # total sales per month-start
    fig2 = px.line(monthly, x="Order Date", y="Sales", title="Monthly Sales Trend", markers=True)  # line chart with a marker per month
    st.plotly_chart(fig2, use_container_width=True)                             # render the monthly trend line

    col1, col2 = st.columns(2)                                                  # two side-by-side filter widgets
    with col1:
        region_filter = st.multiselect("Filter by Region", sorted(df["Region"].unique()), default=sorted(df["Region"].unique()))  # region multi-select, all selected by default
    with col2:
        cat_filter = st.multiselect("Filter by Category", sorted(df["Category"].unique()), default=sorted(df["Category"].unique()))  # category multi-select, all selected by default

    filtered = df[df["Region"].isin(region_filter) & df["Category"].isin(cat_filter)]  # apply both filters to the raw data
    grp = filtered.groupby(["Region", "Category"])["Sales"].sum().reset_index()  # sales summed by region+category combination
    fig3 = px.bar(grp, x="Region", y="Sales", color="Category", barmode="group", title="Sales by Region & Category")  # grouped bar chart
    st.plotly_chart(fig3, use_container_width=True)                             # render the filtered region/category breakdown

# ----------------------------------------------------------------------
# PAGE 2 — Forecast Explorer
# ----------------------------------------------------------------------
elif page == "Forecast Explorer":                                             # render this block only when Page 2 is selected
    st.title("Forecast Explorer")                                              # page heading
    st.caption("Uses XGBoost — the best-performing model from the model comparison in Task 3.")  # context note for the user

    dim = st.selectbox("Select dimension", ["Category", "Region"])              # let the user pick whether to slice by Category or Region
    options = sorted(df[dim].unique())                                          # get the distinct values for whichever dimension was picked
    choice = st.selectbox(f"Select {dim}", options)                             # let the user pick a specific category/region
    horizon = st.slider("Forecast horizon (months ahead)", 1, 3, 3)              # 1-3 month forecast horizon slider, default 3

    sub = df[df[dim] == choice]                                                 # filter the raw data down to the selected slice
    monthly_series = sub.groupby(pd.Grouper(key="Order Date", freq="MS"))["Sales"].sum()  # monthly sales series for that slice

    with st.spinner("Training XGBoost model..."):                                # show a loading spinner while the model trains
        dates, preds, mae, rmse = xgb_forecast(monthly_series, horizon)           # run the cached forecasting function

    hist = monthly_series.reset_index()                                         # convert the historical series to a dataframe for plotting
    hist.columns = ["Date", "Sales"]                                            # rename columns for clarity
    fc = pd.DataFrame({"Date": dates, "Sales": preds})                           # build a dataframe of the forecasted months

    fig = go.Figure()                                                           # start a blank figure so we can add multiple traces
    fig.add_trace(go.Scatter(x=hist["Date"], y=hist["Sales"], mode="lines+markers", name="Actual", line=dict(color="#334155")))  # actual history line
    fig.add_trace(go.Scatter(x=fc["Date"], y=fc["Sales"], mode="lines+markers", name="Forecast", line=dict(color="#dc2626", dash="dash")))  # forecast line, dashed
    fig.update_layout(title=f"{horizon}-Month Forecast: {choice} ({dim})", xaxis_title="Date", yaxis_title="Sales ($)")  # chart titles/axis labels
    st.plotly_chart(fig, use_container_width=True)                              # render the combined actual+forecast chart

    st.subheader("Forecast values")                                             # small section header
    st.dataframe(fc.assign(Sales=fc["Sales"].round(0)), use_container_width=True)  # show the forecast numbers as a table, rounded to whole dollars

    if mae is not None:                                                         # only show accuracy metrics if a backtest was possible
        c1, c2 = st.columns(2)                                                    # two metric boxes side by side
        c1.metric("Backtest MAE (last 3 actual months)", f"${mae:,.0f}")            # mean absolute error from the backtest
        c2.metric("Backtest RMSE", f"${rmse:,.0f}")                                 # root mean squared error from the backtest
    else:
        st.info("Not enough history in this series to backtest MAE/RMSE.")        # fallback message if the slice is too short to backtest

# ----------------------------------------------------------------------
# PAGE 3 — Anomaly Report
# ----------------------------------------------------------------------
elif page == "Anomaly Report":                                                # render this block only when Page 3 is selected
    st.title("Anomaly Report")                                                 # page heading
    st.caption("Isolation Forest (global outliers) vs Z-score on a rolling local mean (local shocks).")  # explains the two methods used

    wdf = compute_anomalies(df)                                                # run the cached anomaly detection function

    fig = go.Figure()                                                          # blank figure for layering multiple traces
    fig.add_trace(go.Scatter(x=wdf["Week"], y=wdf["Sales"], mode="lines", name="Weekly Sales", line=dict(color="#94a3b8")))  # base grey line of all weekly sales
    iso_pts = wdf[wdf["iso_anomaly"] == -1]                                    # subset of weeks flagged by Isolation Forest
    z_pts = wdf[wdf["z_anomaly"]]                                              # subset of weeks flagged by the Z-score method
    fig.add_trace(go.Scatter(x=iso_pts["Week"], y=iso_pts["Sales"], mode="markers", name="Isolation Forest anomaly",
                              marker=dict(color="#dc2626", size=10, symbol="x")))  # red X markers for Isolation Forest anomalies
    fig.add_trace(go.Scatter(x=z_pts["Week"], y=z_pts["Sales"], mode="markers", name="Z-score anomaly",
                              marker=dict(color="#2563eb", size=12, symbol="circle-open", line=dict(width=2))))  # blue open circles for Z-score anomalies
    fig.update_layout(title="Weekly Sales Anomalies", xaxis_title="Week", yaxis_title="Sales ($)")  # chart titles/axis labels
    st.plotly_chart(fig, use_container_width=True)                             # render the anomaly-annotated time series

    st.subheader("Detected anomaly weeks")                                     # small section header
    anomaly_table = wdf[(wdf["iso_anomaly"] == -1) | wdf["z_anomaly"]][["Week", "Sales", "iso_anomaly", "z_anomaly"]].copy()  # keep only weeks flagged by either method
    anomaly_table["iso_anomaly"] = anomaly_table["iso_anomaly"].map({-1: "Yes", 1: "No"})  # convert -1/1 codes to readable Yes/No
    anomaly_table["z_anomaly"] = anomaly_table["z_anomaly"].map({True: "Yes", False: "No"})  # convert True/False to readable Yes/No
    anomaly_table = anomaly_table.rename(columns={"iso_anomaly": "Isolation Forest", "z_anomaly": "Z-score"})  # friendlier column names
    anomaly_table = anomaly_table.sort_values("Sales", ascending=False)          # show the biggest anomalies first
    st.dataframe(anomaly_table, use_container_width=True)                       # render the anomaly table

# ----------------------------------------------------------------------
# PAGE 4 — Product Demand Segments
# ----------------------------------------------------------------------
else:                                                                          # anything not matched above falls through to Page 4
    st.title("Product Demand Segments")                                        # page heading
    st.caption("K-Means clustering (k=4) on sub-category volume, growth, volatility, and avg order value.")  # explains the method used

    feat_df = compute_clusters(df)                                             # run the cached clustering function

    fig = px.scatter(feat_df, x="PC1", y="PC2", color="ClusterLabel", text="Sub-Category",
                      title="Product Sub-Category Demand Segmentation (PCA projection)",
                      hover_data=["TotalVolume", "GrowthRate", "Volatility", "AvgOrderValue"])  # scatter plot colored by cluster label
    fig.update_traces(textposition="top center", marker=dict(size=14, line=dict(width=1, color="black")))  # style the point markers and label position
    st.plotly_chart(fig, use_container_width=True)                             # render the cluster scatter plot

    st.subheader("Sub-category → cluster mapping")                             # small section header
    display_df = feat_df[["Sub-Category", "ClusterLabel", "TotalVolume", "GrowthRate", "Volatility", "AvgOrderValue"]].copy()  # pick columns worth showing
    display_df["TotalVolume"] = display_df["TotalVolume"].round(0)              # round volume to whole dollars for readability
    display_df["GrowthRate"] = (display_df["GrowthRate"] * 100).round(1).astype(str) + "%"  # convert growth rate to a readable percentage string
    display_df["Volatility"] = display_df["Volatility"].round(0)                # round volatility to whole dollars
    display_df["AvgOrderValue"] = display_df["AvgOrderValue"].round(2)          # round average order value to cents
    st.dataframe(display_df.sort_values("ClusterLabel"), use_container_width=True)  # render the table, grouped visually by cluster label

    st.subheader("Recommended stocking strategy")                              # small section header
    st.markdown("""
- **High Volume, Stable Demand** — standard safety-stock replenishment, low monitoring overhead.
- **Growing Demand** — increase reorder frequency and buffer stock ahead of the Nov/Dec peak.
- **Declining Demand** — avoid overstocking; consider phasing down SKU count or bundling.
- **Low Volume, High Volatility** — small, infrequent restocks; watch closely for demand shifts.
""")                                                                            # static markdown block with the business recommendations
