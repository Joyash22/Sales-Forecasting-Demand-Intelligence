Sales Forecasting is an an intelligent sales forecasting system that predicts future product demand, detects unusual sales spikes or drops, segments products by demand pattern, and presents everything through a deployed interactive dashboard.
Task 1 — Data Loading, Merging & Deep Exploration
Load the Superstore Sales CSV using Pandas
Parse the Order Date and Ship Date columns as proper datetime objects
Extract time features: Year, Month, Week Number, Day of Week, Quarter, Season
Check for missing values, duplicates, and data type issues
Aggregate daily sales into weekly and monthly totals 

Task 2 — Time Series Analysis & Decomposition
Plot the overall monthly sales trend across all 4 years
Apply Time Series Decomposition (using statsmodels) to break the sales signal into:
Trend component
Seasonal component
Residual/noise component
Plot all 4 components clearly on one figure


Task 3 — Sales Forecasting using 3 Different Models
This is the core technical task. Build, train, and compare 3 fundamentally different forecasting approaches:
Model 1 — SARIMA (Statistical Model)
Install statsmodels (pip install statsmodels)
Fit a SARIMA model on monthly sales
Choose appropriate (p, d, q) and seasonal (P, D, Q, m) parameters — document why you chose them
Generate a 3-month future forecast with confidence intervals
Plot actual vs forecasted sales
Model 2 — Facebook Prophet (Industry-standard Forecasting Tool)
Install Prophet (pip install prophet)
Prepare data in Prophet's required format (ds, y columns)
Fit the model and generate a 3-month forecast
Plot the forecast with Prophet's built-in trend and seasonality breakdown
Extract and interpret the weekly and yearly seasonality components
Model 3 — XGBoost for Time Series (ML-based Approach)
Convert the time series into a supervised ML problem using lag features:
Lag 1 (sales from 1 month ago)
Lag 2 (sales from 2 months ago)
Lag 3 (sales from 3 months ago)
Rolling mean (3-month moving average)
Month, Quarter, Season as features
Train XGBoost Regressor on these features
Predict the next 3 months
Plot actual vs predicted
Model Comparison Table (Required)
 Create a clear comparison table in your notebook:
Model
MAE
RMSE
MAPE
Forecast for Month 1
Forecast for Month 2
Forecast for Month 3
SARIMA
Prophet
XGBoost
State clearly which model you would recommend for production use and why — based on numbers, not preference.

Task 4 — Product Category & Region Level Forecasting
Repeat the best performing model (from Task 3) separately for each of the following segments:
Furniture category sales
Technology category sales
Office Supplies category sales
West region sales
East region sales
Plot all 5 forecasts together on one comparison chart
Write: which category/region is showing the strongest upcoming growth according to your model?

Task 5 — Anomaly Detection in Sales Data
Use Isolation Forest (from scikit-learn) to detect anomalous sales weeks — weeks where sales were unusually high or unusually low compared to the expected pattern
Mark the anomalies on a time series plot (use a different color/marker for anomaly points)
For each detected anomaly, write a possible real-world explanation (e.g., "spike in November likely corresponds to a festive sale period")
Apply a second anomaly detection method: Z-Score based detection — flag any week where sales deviate more than 2 standard deviations from the rolling mean
Compare: do both methods flag the same anomalies, or do they disagree? What does this tell you?

Task 6 — Product Demand Segmentation using Clustering
Aggregate data at the product sub-category level with features like:
Total sales volume
Sales growth rate (year-over-year)
Sales volatility (standard deviation of monthly sales)
Average order value
Apply K-Means Clustering to segment products into demand groups
Use the Elbow Method to find the optimal number of clusters
Label each cluster meaningfully, for example:
High Volume, Stable Demand
Low Volume, High Volatility
Growing Demand
Declining Demand
Plot clusters using a 2D scatter plot
Write: what stocking strategy would you recommend for each cluster?

Task 7 — Deployment: Interactive Dashboard using Streamlit


The live link - https://sales-forecasting-demand-intelligence-f74prrhaaqruycrhkfclob.streamlit.app/

