#!/usr/bin/env python3
"""
Bird Flight Prediction System for Windmill Safety
=================================================

This script implements a complete end-to-end machine learning pipeline for predicting
bird flight patterns near windmills to enhance safety and reduce bird collisions.

Features:
- Real-time data fetching from eBird API
- Weather data enrichment from OpenWeatherMap API
- Advanced feature engineering
- Hyperparameter optimization with Optuna
- Multiple ML algorithms (Random Forest, SVM, XGBoost, Logistic Regression)
- Comprehensive visualization and analysis
- Model persistence and deployment ready

Author: AI Assistant
Date: 2024
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Import our custom modules
from config import *
from data_fetcher import DataFetcher
from data_preprocessor import DataPreprocessor
from model_trainer import ModelTrainer
from visualization import BirdFlightVisualizer

def main():
    """Main execution function for the bird flight prediction system"""
    
    print("🦅 Bird Flight Prediction System for Windmill Safety")
    print("=" * 60)
    print(f"📍 Windmill Location: {LAT}, {LNG}")
    print(f"🔍 Search Radius: {RADIUS} km")
    print(f"📅 Data Period: Last {DAYS_BACK} days")
    print(f"🎯 Model Trials: {OPTUNA_TRIALS}")
    print("=" * 60)
    
    # Step 1: Data Fetching
    print("\n📡 STEP 1: Data Collection")
    print("-" * 30)
    
    fetcher = DataFetcher()
    
    # Fetch bird observation data
    bird_data = fetcher.fetch_bird_data()
    
    if bird_data.empty:
        print("❌ No bird data available. Exiting...")
        return
    
    print(f"✅ Fetched {len(bird_data)} bird observations")
    
    # Enrich with weather data
    enriched_data = fetcher.enrich_with_weather(bird_data)
    
    # Step 2: Data Preprocessing
    print("\n🔧 STEP 2: Data Preprocessing")
    print("-" * 30)
    
    preprocessor = DataPreprocessor()
    
    # Prepare features
    processed_data = preprocessor.prepare_features(enriched_data, is_training=True)
    
    # Split data
    X_train, X_test, y_train, y_test, feature_columns = preprocessor.split_data(processed_data)
    
    print(f"✅ Training set: {X_train.shape[0]} samples")
    print(f"✅ Testing set: {X_test.shape[0]} samples")
    print(f"✅ Features: {len(feature_columns)}")
    
    # Step 3: Model Training and Optimization
    print("\n🤖 STEP 3: Model Training and Optimization")
    print("-" * 30)
    
    trainer = ModelTrainer()
    
    # Optimize hyperparameters
    study = trainer.optimize_hyperparameters(X_train, y_train)
    
    # Train best model
    best_model, test_accuracy = trainer.train_best_model(X_train, y_train, X_test, y_test)
    
    # Step 4: Model Evaluation
    print("\n📊 STEP 4: Model Evaluation")
    print("-" * 30)
    
    evaluation_results = trainer.evaluate_model(best_model, X_test, y_test)
    
    # Get feature importance
    feature_importance = trainer.get_feature_importance(best_model, feature_columns)
    
    # Step 5: Visualization
    print("\n📈 STEP 5: Visualization and Analysis")
    print("-" * 30)
    
    visualizer = BirdFlightVisualizer()
    
    # Create comprehensive visualizations
    visualizer.plot_data_overview(processed_data)
    visualizer.plot_feature_importance(feature_importance)
    visualizer.plot_model_performance(evaluation_results)
    visualizer.plot_weather_analysis(processed_data)
    
    # Plot prediction insights
    y_pred = evaluation_results['predictions']
    y_prob = evaluation_results['probabilities']
    visualizer.plot_prediction_insights(processed_data.iloc[X_test.index], y_pred, y_prob)
    
    # Step 6: Save Model and Results
    print("\n💾 STEP 6: Save Model and Results")
    print("-" * 30)
    
    # Save the trained model
    trainer.save_model(best_model, 'bird_prediction_model.pkl')
    
    # Save feature importance
    feature_importance.to_csv('feature_importance.csv', index=False)
    
    # Save processed data
    processed_data.to_csv('processed_bird_data.csv', index=False)
    
    # Save evaluation results
    results_summary = {
        'test_accuracy': test_accuracy,
        'best_params': trainer.best_params,
        'feature_count': len(feature_columns),
        'training_samples': X_train.shape[0],
        'testing_samples': X_test.shape[0],
        'model_type': type(best_model).__name__,
        'timestamp': datetime.now().isoformat()
    }
    
    results_df = pd.DataFrame([results_summary])
    results_df.to_csv('model_results.csv', index=False)
    
    # Step 7: Summary Report
    print("\n📋 STEP 7: Summary Report")
    print("-" * 30)
    
    print(f"🎯 Model Performance:")
    print(f"   - Test Accuracy: {test_accuracy:.4f}")
    print(f"   - Model Type: {type(best_model).__name__}")
    print(f"   - Best Parameters: {trainer.best_params}")
    
    print(f"\n📊 Data Summary:")
    print(f"   - Total Observations: {len(processed_data)}")
    print(f"   - Features Created: {len(feature_columns)}")
    print(f"   - Training Samples: {X_train.shape[0]}")
    print(f"   - Testing Samples: {X_test.shape[0]}")
    
    print(f"\n🏆 Top 5 Most Important Features:")
    for idx, row in feature_importance.head(5).iterrows():
        print(f"   {idx+1}. {row['feature']}: {row['importance']:.4f}")
    
    print(f"\n💡 Next Steps:")
    print(f"   1. Deploy model to production environment")
    print(f"   2. Set up real-time data pipeline")
    print(f"   3. Implement windmill control system integration")
    print(f"   4. Monitor model performance over time")
    print(f"   5. Retrain model with new data periodically")
    
    print(f"\n✅ Bird Flight Prediction System completed successfully!")
    print(f"📁 Generated files:")
    print(f"   - bird_prediction_model.pkl (trained model)")
    print(f"   - processed_bird_data.csv (processed dataset)")
    print(f"   - feature_importance.csv (feature rankings)")
    print(f"   - model_results.csv (performance summary)")
    print(f"   - *.png (visualization plots)")

def predict_bird_activity(model, preprocessor, weather_data):
    """
    Make real-time predictions for bird activity
    
    Args:
        model: Trained model
        preprocessor: Fitted preprocessor
        weather_data: Current weather conditions
    
    Returns:
        prediction: Bird activity prediction (0 or 1)
        probability: Prediction confidence
    """
    
    # Create sample data for prediction
    sample_data = pd.DataFrame([{
        'lat': LAT,
        'lng': LNG,
        'obsDt': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'wind_speed': weather_data.get('wind_speed', 0),
        'wind_deg': weather_data.get('wind_deg', 0),
        'temperature': weather_data.get('temperature', 0),
        'humidity': weather_data.get('humidity', 0),
        'pressure': weather_data.get('pressure', 0),
        'precip': weather_data.get('precip', 0),
        'visibility': weather_data.get('visibility', 0),
        'uvindex': weather_data.get('uvindex', 0)
    }])
    
    # Preprocess the data
    processed_sample = preprocessor.prepare_features(sample_data, is_training=False)
    
    # Make prediction
    prediction = model.predict(processed_sample)[0]
    probability = model.predict_proba(processed_sample)[0][1] if hasattr(model, 'predict_proba') else None
    
    return prediction, probability

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n⚠️ Process interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Error occurred: {e}")
        sys.exit(1)
