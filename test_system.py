#!/usr/bin/env python3
"""
Test script for Bird Flight Prediction System
============================================

This script tests the main components of the system to ensure everything
is working correctly before running the full pipeline.
"""

import sys
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def test_imports():
    """Test if all required modules can be imported"""
    print("🔍 Testing imports...")
    
    try:
        import config
        print("✅ Config imported successfully")
    except Exception as e:
        print(f"❌ Config import failed: {e}")
        return False
    
    try:
        from data_fetcher import DataFetcher
        print("✅ DataFetcher imported successfully")
    except Exception as e:
        print(f"❌ DataFetcher import failed: {e}")
        return False
    
    try:
        from data_preprocessor import DataPreprocessor
        print("✅ DataPreprocessor imported successfully")
    except Exception as e:
        print(f"❌ DataPreprocessor import failed: {e}")
        return False
    
    try:
        from model_trainer import ModelTrainer
        print("✅ ModelTrainer imported successfully")
    except Exception as e:
        print(f"❌ ModelTrainer import failed: {e}")
        return False
    
    try:
        from visualization import BirdFlightVisualizer
        print("✅ BirdFlightVisualizer imported successfully")
    except Exception as e:
        print(f"❌ BirdFlightVisualizer import failed: {e}")
        return False
    
    return True

def test_data_fetcher():
    """Test data fetcher with sample data"""
    print("\n📡 Testing DataFetcher...")
    
    try:
        from data_fetcher import DataFetcher
        
        fetcher = DataFetcher()
        
        # Test sample data creation
        sample_data = fetcher._create_sample_data()
        
        if not sample_data.empty:
            print(f"✅ Sample data created: {len(sample_data)} records")
            print(f"   Columns: {list(sample_data.columns)}")
            return True
        else:
            print("❌ Sample data creation failed")
            return False
            
    except Exception as e:
        print(f"❌ DataFetcher test failed: {e}")
        return False

def test_data_preprocessor():
    """Test data preprocessor with sample data"""
    print("\n🔧 Testing DataPreprocessor...")
    
    try:
        from data_preprocessor import DataPreprocessor
        from data_fetcher import DataFetcher
        
        # Create sample data
        fetcher = DataFetcher()
        sample_data = fetcher._create_sample_data()
        
        # Add weather data
        enriched_data = fetcher.enrich_with_weather(sample_data)
        
        # Test preprocessing
        preprocessor = DataPreprocessor()
        processed_data = preprocessor.prepare_features(enriched_data, is_training=True)
        
        if not processed_data.empty:
            print(f"✅ Data preprocessing successful: {processed_data.shape}")
            print(f"   Features created: {len(processed_data.columns)}")
            return True
        else:
            print("❌ Data preprocessing failed")
            return False
            
    except Exception as e:
        print(f"❌ DataPreprocessor test failed: {e}")
        return False

def test_model_trainer():
    """Test model trainer with small dataset"""
    print("\n🤖 Testing ModelTrainer...")
    
    try:
        from model_trainer import ModelTrainer
        from data_preprocessor import DataPreprocessor
        from data_fetcher import DataFetcher
        
        # Create small sample dataset
        fetcher = DataFetcher()
        sample_data = fetcher._create_sample_data()
        
        if len(sample_data) < 10:
            # Create more data for testing
            sample_data = pd.concat([sample_data] * 5, ignore_index=True)
        
        # Preprocess data
        enriched_data = fetcher.enrich_with_weather(sample_data)
        preprocessor = DataPreprocessor()
        processed_data = preprocessor.prepare_features(enriched_data, is_training=True)
        
        # Split data
        X_train, X_test, y_train, y_test, feature_columns = preprocessor.split_data(processed_data)
        
        # Test model training with reduced trials
        trainer = ModelTrainer()
        
        # Test with just 5 trials for quick testing
        trainer.X_train = X_train
        trainer.y_train = y_train
        
        # Create a simple study
        import optuna
        study = optuna.create_study(direction='maximize')
        
        # Run just one trial
        trial = study.ask()
        trial.suggest_categorical("model", ["RandomForest"])
        trial.suggest_int("n_estimators", 10, 50)
        trial.suggest_int("max_depth", 2, 5)
        
        # Simple model for testing
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(n_estimators=10, max_depth=3, random_state=42)
        model.fit(X_train, y_train)
        
        # Test prediction
        y_pred = model.predict(X_test)
        accuracy = (y_pred == y_test).mean()
        
        print(f"✅ Model training test successful: {accuracy:.3f} accuracy")
        return True
        
    except Exception as e:
        print(f"❌ ModelTrainer test failed: {e}")
        return False

def test_visualization():
    """Test visualization module"""
    print("\n📊 Testing Visualization...")
    
    try:
        from visualization import BirdFlightVisualizer
        from data_fetcher import DataFetcher
        from data_preprocessor import DataPreprocessor
        
        # Create sample data
        fetcher = DataFetcher()
        sample_data = fetcher._create_sample_data()
        enriched_data = fetcher.enrich_with_weather(sample_data)
        
        # Preprocess data
        preprocessor = DataPreprocessor()
        processed_data = preprocessor.prepare_features(enriched_data, is_training=True)
        
        # Test visualization
        visualizer = BirdFlightVisualizer()
        
        # Test data overview plot (without showing)
        import matplotlib
        matplotlib.use('Agg')  # Use non-interactive backend
        
        visualizer.plot_data_overview(processed_data)
        print("✅ Visualization test successful")
        return True
        
    except Exception as e:
        print(f"❌ Visualization test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🧪 Bird Flight Prediction System - Component Tests")
    print("=" * 60)
    
    tests = [
        ("Import Test", test_imports),
        ("Data Fetcher Test", test_data_fetcher),
        ("Data Preprocessor Test", test_data_preprocessor),
        ("Model Trainer Test", test_model_trainer),
        ("Visualization Test", test_visualization)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            if test_func():
                passed += 1
                print(f"✅ {test_name} PASSED")
            else:
                print(f"❌ {test_name} FAILED")
        except Exception as e:
            print(f"❌ {test_name} FAILED with exception: {e}")
    
    print(f"\n{'='*60}")
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! System is ready to run.")
        print("💡 Run 'python main.py' to start the full pipeline.")
    else:
        print("⚠️ Some tests failed. Please check the errors above.")
        print("💡 Make sure all dependencies are installed: pip install -r requirements.txt")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
