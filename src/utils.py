from itertools import combinations
from statsmodels.stats.outliers_influence import variance_inflation_factor
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math
import seaborn as sns
import ipaddress





def check_duplicate_records(df):
    duplicates = df[df.duplicated(subset="CustomerID", keep=False)]
    print(f"Total duplicate customerID rows: {len(duplicates)}")



def check_identical_columns(df):
    identical_pairs = []
    for col1, col2 in combinations(df.columns, 2):
        if df[col1].equals(df[col2]):
            identical_pairs.append((col1, col2))

    if identical_pairs:
        for col1, col2 in identical_pairs:
            print(f"  {col1}  ==  {col2}")
    else:
        print("No identical columns found.")



def find_date_objects(df):
    
    total_rows = len(df)
    stats = {}
    
    for col in df.columns:
        date_count = 0
        for idx, val in df[col].items():
            excel_row = idx + 2
            is_date_obj = isinstance(val, pd.Timestamp) or 'datetime' in str(type(val))
            if is_date_obj:
                date_count += 1

        if date_count > 0:
            stats[col] = (date_count / total_rows) * 100

    print("\n" + "=" * 45)
    print(f"{'Column Name':<25} | {'Date Object %'}")
    print("-" * 45)
    if not stats:
        print("No formal Date Objects found in the numeric columns.")
    else:
        for col, pct in sorted(stats.items(), key=lambda x: x[1], reverse=True):
            print(f"{col:<25} | {pct:>18.2f}%")
    print("=" * 45)



def nan_date_objects(df, cols):
    total_replaced = {}
    for col in cols:
        mask = df[col].apply(lambda x: isinstance(x, pd.Timestamp) or 'datetime' in str(type(x)))
        count = mask.sum()
        if count > 0:
            df[col] = df[col].where(~mask, other=np.nan)
            total_replaced[col] = count

    print("=" * 45)
    print("DATE OBJECTS → NaN REPORT")
    print("=" * 45)
    if not total_replaced:
        print("Nothing to replace.")
    else:
        for col, count in sorted(total_replaced.items(), key=lambda x: x[1], reverse=True):
            pct = (count / len(df)) * 100
            print(f"{col:<30} {count} replaced ({pct:.2f}%)")
    print("=" * 45)
    return df



def validate_registration_dates(df, date_col='RegistrationDate'):
    converted_dates = pd.to_datetime(df[date_col], errors='coerce')
    
    # Check 1: Is it a valid date format?
    format_invalid = converted_dates.isna() & df[date_col].notna()
    
    # Check 2: Is the year 2026 or greater?
    year_invalid = converted_dates.dt.year >= 2026
    
    # Combine both checks
    invalid_mask = format_invalid | year_invalid
    invalid_rows = df[invalid_mask][date_col]
    
    total_invalid = invalid_mask.sum()
    print(f"--- Date Validity Report for '{date_col}' ---")
    if total_invalid == 0:
        print("All dates are valid")
    else:
        print(f"Found {total_invalid} invalid date entries (corrupted or year >= 2026).")
        print("Examples of invalid values found:")
        print(invalid_rows.head(10))
        
    return invalid_rows



def find_missing_values(df):
    total_rows = len(df)
    stats = {}

    for col in df.columns:
        missing_count = df[col].isna().sum()
        if missing_count > 0:
            stats[col] = (missing_count / total_rows) * 100

    # Final Summary Table
    print("\n" + "=" * 45)
    print(f"{'Column Name':<25} | {'Missing %'}")
    print("-" * 45)
    if not stats:
        print("No missing values found.")
    else:
        for col, pct in sorted(stats.items(), key=lambda x: x[1], reverse=True):
            print(f"{col:<25} | {pct:>18.2f}%")
    print("=" * 45)



def check_special_characters(df,checks):
    for col in df.select_dtypes(include='object').columns:
        col_series = df[col].astype(str)
        col_issues = {}

        for issue_name, pattern in checks.items():
            mask = col_series.str.contains(pattern, regex=True, na=False)
            count = mask.sum()
            if count > 0:
                col_issues[issue_name] = (count, mask)

        if col_issues:
            print(f"\nColumn: {col}")
            for issue_name, (count, mask) in col_issues.items():
                pct = (count / len(df)) * 100
                print(f"  {issue_name:<30} {count} rows ({pct:.2f}%)")
                for val in df[col][mask].head(2).tolist():
                    print(f"    >>> {repr(val)}")
        else:
            print(f"no special characters found in {col}")



def check_types(df):
    type_matrix = df.apply(lambda col: col.apply(lambda x: type(x).__name__).value_counts())
    mixed_cols = type_matrix.columns[type_matrix.notna().sum() >= 2].tolist()
    print(f"Columns with mixed types: {mixed_cols}\n")
    print(type_matrix.T.to_string())



def correct_types(df,l):
    for col in l:
        before = df[col].isna().sum()
        df[col] = pd.to_numeric(df[col], errors='coerce')
        after = df[col].isna().sum()
        new_nans = after - before
        print(f"{col:<30} {new_nans} new NaNs introduced")



def vis_and_save_histograms(df,cols,filename):
    df[cols].hist(bins=30, figsize=(20, 15))
    plt.tight_layout()
    plt.savefig(f'../reports/{filename}', dpi=150, bbox_inches='tight')
    plt.show()



def vis_and_save_boxplots(df,cols,filename):
    ncols = 2
    nrows = math.ceil(len(cols) / ncols)
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(20, nrows * 4))
    axes = axes.flatten()
    for i, col in enumerate(cols):
        df[col].dropna().plot(kind='box', ax=axes[i])
        axes[i].set_title(col)
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    plt.tight_layout()
    plt.savefig(f'../reports/{filename}', dpi=150, bbox_inches='tight')
    plt.show()



def vis_and_save_scatterplots(df,cols,filename):
    ncols = 2
    nrows = math.ceil(len(cols) / ncols)
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(20, nrows * 4))
    axes = axes.flatten()
    for i, col in enumerate(cols):
        axes[i].scatter(df[col], df['Churn'], alpha=0.3, s=5)
        axes[i].set_xlabel(col)
        axes[i].set_ylabel('Churn')
        axes[i].set_title(f'{col} vs Churn')
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    plt.tight_layout()
    plt.savefig(f'../reports/{filename}', dpi=150, bbox_inches='tight')
    plt.show()



def print_min_max(df,cols):
    for col in cols:
        print(f"{col}: [{df[col].min():.2f}, {df[col].max():.2f}]")



def check_valid_bounds(df,col1,col2):
    invalid = df[df[col1] > df[col2]]
    print(f"Rows where {col1} > {col2}: {len(invalid)}")
    if len(invalid) > 0:
        print(invalid[[col1, col2]])



def corr_study(df,cols):
    # ── 1. Correlation Heatmap ──────────────────────────────────────────
    corr_matrix = df[cols].corr()
    
    plt.figure(figsize=(20, 16))
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
                center=0, square=True, linewidths=0.5, annot_kws={'size': 7})
    plt.title('Correlation Matrix', fontsize=16)
    plt.tight_layout()
    plt.show()
    
    # ── 2. Highly Correlated Pairs (|corr| > 0.8) ──────────────────────
    threshold = 0.8
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    
    high_corr_pairs = [
        (col, row, upper.loc[row, col])
        for col in upper.columns
        for row in upper.index
        if pd.notna(upper.loc[row, col]) and abs(upper.loc[row, col]) > threshold
    ]
    
    print("\n" + "="*55)
    print(f"HIGHLY CORRELATED PAIRS (|corr| > {threshold})")
    print("="*55)
    if high_corr_pairs:
        for col1, col2, corr_val in sorted(high_corr_pairs, key=lambda x: abs(x[2]), reverse=True):
            print(f"  {col1:<30} {col2:<30} {corr_val:.3f}")
    else:
        print("✅ No highly correlated pairs found.")



def vif_study(df, cols):
    cols_for_vif = [col for col in cols if df[col].nunique() > 2]
    vif_data = pd.DataFrame({
        'Feature': cols_for_vif,
        'VIF'    : [variance_inflation_factor(df[cols_for_vif], i) for i in range(len(cols_for_vif))]
    })
    
    vif_data = vif_data.sort_values('VIF', ascending=False).reset_index(drop=True)
    
    print(vif_data.to_string(index=False))
    return vif_data



def is_private_ip(ip):
    try:
        return int(ipaddress.ip_address(ip).is_private)
    except:
        return None


def validate_input(vector):
    if vector[0] not in (0, 1):
        print("FavoriteSeason_Automne must be 0 or 1")
        return False
    if vector[1] <= 0:
        print("Frequency must be > 0")
        return False
    if not (1 <= vector[2] <= 12):
        print("PreferredMonth must be between 1 and 12")
        return False
    if vector[3] <= 0:
        print("FirstPurchaseDaysAgo must be > 0")
        return False
    if vector[4] != int(vector[4]):
        print("TotalTransactions must be an integer")
        return False
    return True






