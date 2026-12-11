# Part C --- Customer Intelligence

## 1. Customer Segmentation

### Method

The `customers.csv` dataset contained 1,800 customers. Four behavioural
features were standardised using `StandardScaler`: `monthly_orders`,
`avg_order_value_inr`, `promo_share` and `late_night_share`. K-Means was
run for K=2 through K=7 with `n_init=10` and `random_state=42`. WCSS and
the Dunn index were used to compare solutions.

### Cluster evaluation

    K        WCSS   Dunn Index
  --- ----------- ------------
    2   3587.0425       0.1740
    3    900.6426       0.3342
    4    811.7905       0.0108
    5    741.7513       0.0138
    6    702.1487       0.0282
    7    667.2131       0.0282

K=3 was selected because WCSS drops substantially from K=2 to K=3 and
K=3 has the highest Dunn index.

## 2. Segment Profiles and PCA

### Segment profiles

  ---------------------------------------------------------------------------------------
     Segment   Customers    Monthly Avg. order      Promo   Late-night Business name
                             orders  value (₹)      share        share 
  ---------- ----------- ---------- ---------- ---------- ------------ ------------------
           0         338       5.08     647.27       0.15         0.40 Premium Late-Night
                                                                       Customers

           1         842       3.06     280.62       0.10         0.05 Low-Engagement
                                                                       Customers

           2         620       9.01     421.31       0.45         0.10 Promotion-Driven
                                                                       Frequent Customers
  ---------------------------------------------------------------------------------------

Recommended actions: - **Segment 0:** Premium late-night menus,
exclusive dishes and priority delivery. - **Segment 1:** Re-engagement
campaigns, personalised recommendations and first-return incentives. -
**Segment 2:** Targeted promotions, loyalty rewards and
minimum-order-value offers to protect margins.

The city distribution was relatively uniform across the three segments.

### PCA

  Component     Explained variance
  ----------- --------------------
  PC1                       53.41%
  PC2                       40.46%
  PC3                        3.37%
  PC4                        2.76%

The first two components explain 93.87% of total variance; three
components are needed to reach at least 95%.

    Segment   PC1 centroid   PC2 centroid
  --------- -------------- --------------
          0         1.4340         2.2305
          1        -1.5106         0.0398
          2         1.2697        -1.2700

**PCA limitation:** The two-dimensional PCA representation captures
93.87% of the total variance, meaning some information from the original
four-dimensional feature space is lost. PCA maximises variance rather
than cluster separation, so visual distances between projected clusters
may not fully represent their separation in the original feature space.

## 3. Anomaly Detection

### Method

Anomaly detection used all 11,960 cleaned orders and the 120 known
anomalous order IDs in `anomaly_truth.csv`. Methods: 1. Z-score on
`order_value_inr`, flagging absolute z-scores greater than 3. 2. IQR on
`order_value_inr`, using 1.5 × IQR bounds. 3. Isolation Forest on
`items`, `order_value_inr`, `distance_km`, `prep_time_min` and
`rider_load`, with median imputation, contamination 0.01 and random seed
42.

### Results

  Method                    Flagged   True positives   Precision   Recall       F1
  ----------------------- --------- ---------------- ----------- -------- --------
  Z-score                       120              120      1.0000   1.0000   1.0000
  IQR                           156              120      0.7692   1.0000   0.8696
  Isolation Forest (1%)         120              117      0.9750   0.9750   0.9750

### Contamination sensitivity

    Contamination   Flagged   True positives   Precision   Recall       F1
  --------------- --------- ---------------- ----------- -------- --------
            0.005        60               60      1.0000   0.5000   0.6667
            0.010       120              117      0.9750   0.9750   0.9750
            0.020       240              120      0.5000   1.0000   0.6667

A 1% contamination setting gave the best balance, with precision, recall
and F1 all equal to 0.975.

### Recommendation and limitations

Z-score achieved the best performance on this dataset, detecting all 120
known anomalies with 100% precision and recall. However, order value is
highly right-skewed (skewness 10.4566), so the distribution is not well
represented by a symmetric normal model. Extreme observations can
distort the mean and standard deviation, causing masking and reducing
sensitivity to other anomalies. IQR also detected all 120 anomalies but
flagged 36 additional normal orders. Isolation Forest at 1%
contamination is a strong multivariate alternative, achieving 0.975
precision, recall and F1, and is recommended when anomalies arise from
combinations of behavioural features. These results are specific to this
dataset and should be validated on new data.

## 4. Item-Based Collaborative Filtering

### Dataset and split

`interactions.csv` contained 19,694 ratings, 2,996 unique users and 80
unique restaurants, with no duplicate user--restaurant pairs. Matrix
sparsity was 0.9178 (91.78%). The data was split 80/20 with
`random_state=42`.

  Split        Ratings
  ---------- ---------
  Training      15,755
  Testing        3,939
  Total         19,694

### Method

A user--restaurant matrix was built from training data. Ratings were
mean-centred using each user's training mean; missing values were filled
with zero for cosine similarity. Item-item cosine similarity was
computed between restaurant columns. Predictions used only positive
similarities, selecting at most the 10 highest-similarity restaurants
already rated by the user. Similarity ties were resolved by smaller
restaurant ID. Predictions used the user's mean plus the
similarity-weighted mean-centred ratings. If no positive neighbours were
available, the user's mean was used; if the user had no training
ratings, the global training mean was used.

The similarity matrix was 80 × 80 and contained 2,204 positive
off-diagonal similarities.

### Test evaluation

  Model                                    RMSE
  ------------------------------------ --------
  Global-mean baseline                   1.1751
  Item-based collaborative filtering     1.0055

The item-based model improved RMSE by 14.44% compared with the
global-mean baseline.

### Top-five recommendations

After evaluation, the model was refitted using all 19,694 interactions.
Previously rated restaurants were excluded. Predictions were sorted by
rounded score (six decimal places), then by ascending restaurant ID.

  -----------------------------------------------------------------------
         User      Rank 1      Rank 2      Rank 3      Rank 4      Rank 5
  ----------- ----------- ----------- ----------- ----------- -----------
            1 71 (2.4691) 58 (2.3439) 56 (2.2886) 46 (2.2824)  6 (2.2787)

            2 42 (4.7815) 68 (4.7236) 10 (4.6988)  8 (4.6801) 59 (4.6446)

            3  1 (4.0000) 11 (4.0000) 12 (4.0000) 13 (4.0000) 14 (4.0000)
  -----------------------------------------------------------------------

All three restaurant ID lists match the expected reference lists.

## 5. Overall Conclusion

Part C applied customer segmentation, dimensionality reduction, anomaly
detection and item-based collaborative filtering. The customer analysis
identified three behavioural segments with distinct business actions.
The first two PCA components retained 93.87% of the variance. Anomaly
detection results varied by method and parameter; the perfect Z-score
result should be interpreted in light of the highly right-skewed
order-value distribution. The item-based recommender achieved an RMSE of
1.0055, improving on the global-mean baseline by 14.44%, and reproduced
the expected top-five restaurant lists for users 1, 2 and 3. These
findings are based on the supplied datasets and should be validated on
new operational data before deployment.
