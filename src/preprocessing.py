import pandas as pd
import numpy as np
from sklearn.preprocessing import OrdinalEncoder
from utils import nan_date_objects,correct_types


df = pd.read_excel("../data/raw/raw.xlsx")

#excluding columns that will be dropped later
cols_with_date_corruption = [
    'AvgProductsPerTransaction',
    'MonetaryMax',
    'AvgQuantityPerTransaction',
    'MonetaryTotal',
    'AvgDaysBetweenPurchases',
    'MonetaryAvg'
]

df = nan_date_objects(df, cols_with_date_corruption)

#correct types 
type_cast_list = ['MonetaryTotal', 'MonetaryAvg', 'MonetaryMax', 'AvgQuantityPerTransaction',
                  'AvgDaysBetweenPurchases', 'AvgProductsPerTransaction']
correct_types(df,type_cast_list)


# clean erros in SatisfactionScore and SupportTicketsCount
df['SatisfactionScore'] = df['SatisfactionScore'].replace([-1, 99], np.nan)
df['SupportTicketsCount'] = df['SupportTicketsCount'].replace([-1, 999], np.nan)
print(f"SatisfactionScore NaNs:   {df['SatisfactionScore'].isna().sum()}")
print(f"SupportTicketsCount NaNs: {df['SupportTicketsCount'].isna().sum()}")


#parse dates
df['RegistrationDate'] = pd.to_datetime(df['RegistrationDate'])
df['RegistrationDay']   = df['RegistrationDate'].dt.day
df['RegistrationMonth'] = df['RegistrationDate'].dt.month
df['RegistrationYear']  = df['RegistrationDate'].dt.year
df.drop(columns=['RegistrationDate'], inplace=True)


#encoding categorical features excluding the ones that will be dropped later

# ── 1. Ordinal Encoding ──────────────────────────────────────────────────────
ordinal_mappings = {
    'AgeCategory'       : [ 'Inconnu','18-24', '25-34', '35-44', '45-54', '55-64', '65+'],
    'SpendingCategory'  : ['Low', 'Medium', 'High', 'VIP'],
    'LoyaltyLevel'      : ['Nouveau', 'Jeune', 'Établi', 'Ancien'],
    'BasketSizeCategory': ['Petit', 'Moyen', 'Grand'],
    'RFMSegment'        : ['Dormants', 'Potentiels', 'Fidèles', 'Champions'],
    'PreferredTimeOfDay': ['Matin', 'Midi', 'Après-midi', 'Soir'],
}
for col, order in ordinal_mappings.items():
    enc = OrdinalEncoder(categories=[order], handle_unknown='use_encoded_value', unknown_value=-1)
    df[col] = enc.fit_transform(df[[col]])

# ── 2. One-Hot Encoding ──────────────────────────────────────────────────────
onehot_cols = [
    'FavoriteSeason', 'Region', 
    'WeekendPreference', 'ProductDiversity', 'Gender',
    'AccountStatus'
]
df = pd.get_dummies(df, columns=onehot_cols, drop_first=False, dtype=int)
new_onehot_cols = [c for c in df.columns if any(c.startswith(col + '_') for col in onehot_cols)]

# ── 3. Target Encoding for Country ──────────────────────────────────────────
country_target_mean = df.groupby('Country')['Churn'].mean()
df['Country'] = df['Country'].map(country_target_mean)


cols_to_drop = [
    'CustomerID',
    #dropped for 0 variance
    'NewsletterSubscribed',
    #dropped for being duplicates of other columns
    'UniqueInvoices','NegativeQuantityCount',
    #dropped for strong correlation with other features
    'UniqueProducts',     
    'UniqueDescriptions',
    'MonetaryMin',             
    'MaxQuantity',
    'MinQuantity',
    'MonetaryStd',
    'TotalQuantity',           
    'AvgLinesPerInvoice',    
    'CustomerTenureDays',      
    'PreferredHour',               
    'WeekendPurchaseRatio',
    'ProductDiversity_Modéré',
    'Region_UK',
    'CustomerType',

    #dropped to avoid target leakage
   'Recency', # After looking at its scatter plot, turns out it maps perfectly to Churn which means churn was defined as "Last purchase was X days ago"
   'RFMSegment', 'LoyaltyLevel', 'AvgDaysBetweenPurchases', #these were inflating performances to up to 0.96 accuracy and 0.99 auc which I took as a sign of
                                                            #target leakage 
   'ChurnRiskCategory' #straight forward target leakage
]
 
df = df.drop(columns=cols_to_drop)



df.to_excel('../data/processed/processed.xlsx', index=False)
