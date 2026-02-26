import pandas as pd

def preprocess_data(df):

    # Fill missing income
    df['Income'] = df['Income'].fillna(df['Income'].median())

    # Feature Engineering
    df['Age'] = 2026 - df['Year_Birth']
    df['Dt_Customer'] = pd.to_datetime(df['Dt_Customer'], dayfirst=True)
    reference_date = df['Dt_Customer'].max()
    df['Customer_Tenure_Days'] = (reference_date - df['Dt_Customer']).dt.days

    df['Total_Spending'] = (
        df['MntWines'] +
        df['MntFruits'] +
        df['MntFishProducts'] +
        df['MntGoldProds'] +
        df['MntMeatProducts'] +
        df['MntSweetProducts']
    )

    df['Total_Children'] = df['Kidhome'] + df['Teenhome']

    # Clean categories
    df['Education'] = df['Education'].replace({
        "Basic": "Undergraduate",
        "2n Cycle": "Undergraduate",
        "Graduation": "Graduate",
        "Master": "Postgraduate",
        "PhD": "Postgraduate"
    })

    df['Living_With'] = df['Marital_Status'].replace({
        "Married": "Partner",
        "Together": "Partner",
        "Single": "Alone",
        "Divorced": "Alone",
        "Widow": "Alone",
        "Absurd": "Alone",
        "YOLO": "Alone"
    })

    # Drop columns
    cols = ['ID','Year_Birth','Marital_Status','Kidhome','Teenhome','Dt_Customer']
    spending_cols = [
        'MntWines','MntFruits','MntMeatProducts',
        'MntFishProducts','MntSweetProducts','MntGoldProds'
    ]

    df = df.drop(cols + spending_cols, axis=1)

    # Remove outliers
    df = df[df['Age'] < 90]
    df = df[df['Income'] < 600000]

    return df