import joblib
import pandas as pd
import numpy as np
from .preprocess import preprocess_data


def predict_cluster(df_original):

    # Keep copy of original
    df_processed = preprocess_data(df_original.copy())

    # Load models
    model = joblib.load("models/clustering_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    pca = joblib.load("models/pca.pkl")
    encoder = joblib.load("models/encoder.pkl")

    cat_cols = ['Education','Living_With']

    # Encode categorical
    encoded = encoder.transform(df_processed[cat_cols])

    encoded_df = pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out(cat_cols),
        index=df_processed.index
    )

    df_model = pd.concat(
        [df_processed.drop(columns=cat_cols), encoded_df],
        axis=1
    )

    # Scale
    scaled = scaler.transform(df_model)

    # PCA
    reduced = pca.transform(scaled)

    # Predict
    clusters = model.predict(reduced)

    # Attach cluster only to processed dataframe
    df_processed["Cluster"] = clusters

    return df_processed