# Credit Card Spend Clustering: Unsupervised Customer Segmentation

## Overview

Can unsupervised learning segment credit card customers based on spending patterns, and which factors best explain those segments? 

Traditional customer segmentation relies on static demographic rules (income, age, credit score) that often overlook nuanced behavioral patterns. This project applies unsupervised machine learning (**K-Means Clustering** and **Principal Component Analysis**) to transaction-level credit card data to uncover natural customer groupings. By identifying actionable behavioral profiles, financial institutions can optimize marketing campaigns, tailor credit card rewards, and improve risk management.

---

## Dataset & Feature Engineering

### Data Source
The analysis uses the **Credit Card Transactions Dataset** from Kaggle (Priyam Choksi), containing transaction records, customer demographics, and merchant location data.

### Data Pipeline
1. **Data Cleaning:**
   * Removed fraudulent transactions (`is_fraud == 1`) to focus on legitimate consumer behavior.
   * Dropped or anonymized personally identifiable information (PII) while grouping transactions by anonymized card number (`cc_num`).
2. **Feature Engineering:**
   * **Demographic & Diversity Metrics:** Calculated customer age (`avg_age`), average city population (`avg_city_pop`), unique merchant categories, unique states transacted in, and `spending_diversity` ($\text{unique categories} / \text{number of transactions}$).
   * **Spending Aggregations:** Computed `total_spent`, `avg_spent`, `max_spent`, and `num_transactions` per customer.
   * **Category Proportions:** Normalized raw category spending into relative percentages (`category_spend_pct` across 14 categories) so clustering reflects spending *distribution* rather than raw spend volume alone.
3. **Scaling:**
   * Selected all **9 numerical aggregated features** and **14 category percentage features** (23 features total).
   * Standardized all features using `StandardScaler` ($\mu = 0, \sigma = 1$) to prevent large-scale features (like total spend) from dominating Euclidean distance calculations.

---

## Methodology

* **Optimal Cluster Selection:** Fitted K-Means models for $K \in [2, 10]$ and evaluated inertia (within-cluster sum of squares). Using `KneeLocator`, the optimal elbow point was identified at **$K = 6$**.
* **Dimensionality Reduction:** Applied **PCA** to project the 23-dimensional feature space into 2 principal components (capturing **36.20%** of total variance: PC1 = 22.24%, PC2 = 13.96%) for cluster visualization.
* **Cluster Profiling:** Evaluated feature Z-scores across clusters via heatmaps, box plots, and per-cluster radar charts to define distinct behavioral personas.

---

## Key Exploratory Insights

* **Age vs. Total Spend:** Total spending trends downward as customer age increases ($r = -0.29$).
* **Spend Concentration:** `spending_diversity` and `total_spent` exhibit a strong negative correlation ($r = -0.79$), showing that higher-spending customers tend to concentrate their purchases in specific categories rather than spreading spend thinly.
* **Bimodal Transaction Size:** Average transaction amounts display a bimodal distribution peaking around **~$60** (everyday purchases) and **~$90** (discretionary/luxury purchases).
* **Baseline Category Leaders:** Across the entire population, in-store groceries (`grocery_pos`, 16%) and gas/transport (`gas_transport`, 11%) account for the highest mean spend proportions.

---

## Customer Segments ($K = 6$)

| Cluster | Segment Name | Avg Age | Avg Total Spend | Key Differentiating Features (Z-Score) | Strategic Business Recommendations |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **0** | **Everyday Essential Savers** | ~56 | Moderate | `gas_transport` ($z=0.80$), `personal_care` ($z=0.72$), `grocery_pos` ($z=0.67$) | Cash-back rewards on gas and groceries, auto-reload discounts, and budgeting tools. |
| **1** | **Family Dining & Home Nurturers** | ~66 | Low / Prudent | `food_dining` ($z=1.74$), `kids_pets` ($z=1.55$), `avg_age` ($z=0.95$) | Family-oriented reward bundles (dining + household perks) and engagement nudges to boost transaction frequency. |
| **2** | **Affluent Travel & Home Shoppers** | ~38 | ~$113,577 | `travel` ($z=2.28$), `avg_spent` ($z=1.82$), `home` ($z=0.81$) | Premium travel cards featuring airline miles, airport lounge access, and luxury lifestyle privileges. |
| **3** | **Entertainment & Misc Enthusiasts** | ~21 | ~$121,727 | `entertainment` ($z=3.73$), `misc_pos` ($z=3.23$), `misc_net` ($z=3.13$) | Streaming service partnerships, live event presales, and cash back on entertainment and electronics. |
| **4** | **Health & Online Grocery Mix** | ~33 | Moderate | `grocery_net` ($z=1.22$), `health_fitness` ($z=0.96$), `misc_pos` ($z=0.69$) | Online grocery delivery credits, gym/fitness membership rebates, and app-based push promotions. |
| **5** | **High-Spend Omni-Grocery & Online Shoppers** | ~37 | ~$159,222 | `avg_spent` ($z=1.45$), `shopping_net` ($z=1.24$), `grocery_pos` ($z=1.23$) | Higher credit limits, accelerated online/grocery cash-back tiers, same-day delivery perks, and BNPL options. |

---

## Limitations & Future Work

* **PCA Variance Trade-off:** The first two principal components explain 36.20% of total variance across 23 features, meaning 2D projections simplify higher-dimensional cluster boundaries.
* **Spherical Cluster Assumption:** K-Means assumes spherical, equally sized clusters and is sensitive to outliers. Future iterations should benchmark density-based (**DBSCAN**) or **Hierarchical Clustering** to capture non-spherical groupings.
* **Temporal & Predictive Modeling:** Incorporating time-series features (monthly spend volatility, seasonality) and feeding cluster labels into downstream supervised models (e.g., gradient boosted trees or neural networks) could improve default risk prediction and product adoption forecasting.[cite: 1]
