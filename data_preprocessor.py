import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from config import *

class DataPreprocessor:
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.is_fitted = False
        
    def create_features(self, df):
        """Create engineered features from raw data"""
        print("🔧 Creating engineered features...")
        
        # Convert observation date to datetime
        df['obsDt'] = pd.to_datetime(df['obsDt'])
        
        # Time-based features
        df['hour'] = df['obsDt'].dt.hour
        df['day_of_week'] = df['obsDt'].dt.dayofweek
        df['month'] = df['obsDt'].dt.month
        
        # Time of day categories
        df['time_of_day'] = df['hour'].apply(
            lambda x: 'morning' if 5 <= x < 12 
            else ('afternoon' if 12 <= x < 17 
                  else 'evening' if 17 <= x < 21 
                  else 'night')
        )
        
        # Season classification
        df['season'] = ((df['month'] % 12) // 3 + 1).map({
            1: 'Winter', 2: 'Spring', 3: 'Summer', 4: 'Fall'
        })
        
        # Bird activity features
        df['bird_count'] = df['howMany'].fillna(1)
        df['bird_presence'] = 1  # All fetched observations indicate presence
        
        # Location features
        df['distance_from_center'] = np.sqrt(
            (df['lat'] - LAT)**2 + (df['lng'] - LNG)**2
        )
        
        # Weather-based features
        df['wind_speed_cat'] = pd.cut(
            df['wind_speed'], 
            bins=[0, 5, 10, 15, 25], 
            labels=['calm', 'light', 'moderate', 'strong']
        )
        
        df['temperature_cat'] = pd.cut(
            df['temperature'],
            bins=[-10, 10, 20, 30, 50],
            labels=['cold', 'cool', 'warm', 'hot']
        )
        
        # Interaction features
        df['wind_temp_interaction'] = df['wind_speed'] * df['temperature']
        
        print(f"✅ Created {len(df.columns)} features from {len(df)} observations")
        return df
    
    def encode_categorical_features(self, df, is_training=True):
        """Encode categorical features using LabelEncoder"""
        print("🔤 Encoding categorical features...")
        
        categorical_features = [
            'time_of_day', 'season', 'wind_speed_cat', 'temperature_cat'
        ]
        
        for feature in categorical_features:
            if feature in df.columns:
                if is_training:
                    # Fit and transform for training data
                    le = LabelEncoder()
                    df[feature] = le.fit_transform(df[feature].astype(str))
                    self.label_encoders[feature] = le
                else:
                    # Transform for test data using fitted encoder
                    if feature in self.label_encoders:
                        df[feature] = self.label_encoders[feature].transform(
                            df[feature].astype(str)
                        )
        
        print(f"✅ Encoded {len(categorical_features)} categorical features")
        return df
    
    def scale_numerical_features(self, df, is_training=True):
        """Scale numerical features using StandardScaler"""
        print("📏 Scaling numerical features...")
        
        numerical_features = [
            'wind_speed', 'wind_deg', 'temperature', 'humidity', 'pressure',
            'precip', 'visibility', 'uvindex',
            'hour', 'day_of_week', 'month', 'bird_count', 'distance_from_center',
            'wind_temp_interaction'
        ]
        
        # Filter to features that exist in the dataframe
        available_features = [f for f in numerical_features if f in df.columns]
        
        if is_training:
            # Fit and transform for training data
            df[available_features] = self.scaler.fit_transform(df[available_features])
            self.is_fitted = True
        else:
            # Transform for test data using fitted scaler
            if self.is_fitted:
                df[available_features] = self.scaler.transform(df[available_features])
        
        print(f"✅ Scaled {len(available_features)} numerical features")
        return df
    
    def prepare_features(self, df, is_training=True):
        """Complete feature preparation pipeline"""
        print("🔄 Running complete feature preparation pipeline...")
        
        # Create engineered features
        df = self.create_features(df)
        
        # Encode categorical features
        df = self.encode_categorical_features(df, is_training)
        
        # Scale numerical features
        df = self.scale_numerical_features(df, is_training)
        
        # Fill any remaining NaN values
        df = df.fillna(0)
        
        print(f"✅ Feature preparation complete. Final shape: {df.shape}")
        return df
    
    def split_data(self, df, target_column='bird_presence'):
        """Split data into training and testing sets"""
        print("✂️ Splitting data into training and testing sets...")
        
        # Get all available features (excluding target and metadata)
        exclude_columns = [
            target_column, 'obsDt', 'comName', 'locName', 'howMany'
        ]
        
        feature_columns = [col for col in df.columns if col not in exclude_columns]
        
        X = df[feature_columns]
        y = df[target_column]
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )
        
        print(f"✅ Split complete:")
        print(f"   Training set: {X_train.shape[0]} samples")
        print(f"   Testing set: {X_test.shape[0]} samples")
        print(f"   Features: {len(feature_columns)}")
        
        return X_train, X_test, y_train, y_test, feature_columns
    
    def get_feature_importance_data(self, df):
        """Get feature names and their importance for analysis"""
        exclude_columns = ['obsDt', 'comName', 'locName', 'howMany', 'bird_presence']
        feature_columns = [col for col in df.columns if col not in exclude_columns]
        
        return feature_columns
