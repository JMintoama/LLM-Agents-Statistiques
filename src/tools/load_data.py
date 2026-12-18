from .common import read_df

def load_data(path: str) -> dict:
    """Résumé du jeu de données : taille, colonnes, valeurs manquantes, statistiques."""
    df = read_df(path)
    return {
        "n_rows": len(df),
        "columns": list(df.columns),
        "date_range": [str(df["dteday"].min().date()), str(df["dteday"].max().date())],
        "missing": df.isna().sum().to_dict(),
        "describe": df[["cnt", "temp", "hum", "windspeed"]].describe().round(2).to_dict(),
    }