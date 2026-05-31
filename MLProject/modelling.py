import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import mlflow
import mlflow.sklearn
import os
import shutil

if __name__ == "__main__":
    print("Loading data...")
    # MLProject dijalankan dari folder MLProject/, sehingga path relatifnya langsung menunjuk ke data_preprocessing/
    df = pd.read_csv('data_preprocessing/insurance_clean.csv')

    X = df.drop('charges', axis=1)
    y = df['charges']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    with mlflow.start_run():
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        score = model.score(X_test, y_test)
        mlflow.log_metric("r2_score", score)
        
        # Log model ke folder mlruns
        mlflow.sklearn.log_model(model, "model")
        
        # Ekstra: Save model secara eksplisit ke suatu folder agar gampang diakses Docker Build nanti
        if os.path.exists("saved_model"):
            shutil.rmtree("saved_model")
        mlflow.sklearn.save_model(model, "saved_model")
        
        print(f"Model berhasil dilatih dengan R2 Score: {score}")