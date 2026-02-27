import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class BirdFlightVisualizer:
    def __init__(self):
        plt.style.use('seaborn-v0_8')
        self.colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#8B5A3C']
        
    def plot_data_overview(self, df):
        """Create comprehensive data overview plots"""
        print("📊 Creating data overview visualizations...")
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Bird Flight Data Overview', fontsize=16, fontweight='bold')
        
        # 1. Observations over time
        df['obsDt'] = pd.to_datetime(df['obsDt'])
        daily_counts = df.groupby(df['obsDt'].dt.date).size()
        axes[0, 0].plot(daily_counts.index, daily_counts.values, marker='o', color=self.colors[0])
        axes[0, 0].set_title('Daily Bird Observations')
        axes[0, 0].set_xlabel('Date')
        axes[0, 0].set_ylabel('Number of Observations')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 2. Time of day distribution
        time_counts = df['time_of_day'].value_counts()
        axes[0, 1].pie(time_counts.values, labels=time_counts.index, autopct='%1.1f%%', colors=self.colors)
        axes[0, 1].set_title('Observations by Time of Day')
        
        # 3. Season distribution
        season_counts = df['season'].value_counts()
        axes[0, 2].bar(season_counts.index, season_counts.values, color=self.colors[1])
        axes[0, 2].set_title('Observations by Season')
        axes[0, 2].set_ylabel('Number of Observations')
        
        # 4. Weather conditions
        axes[1, 0].scatter(df['temperature'], df['wind_speed'], alpha=0.6, color=self.colors[2])
        axes[1, 0].set_xlabel('Temperature (°C)')
        axes[1, 0].set_ylabel('Wind Speed (m/s)')
        axes[1, 0].set_title('Weather Conditions')
        
        # 5. Location distribution
        axes[1, 1].scatter(df['lng'], df['lat'], alpha=0.6, color=self.colors[3])
        axes[1, 1].set_xlabel('Longitude')
        axes[1, 1].set_ylabel('Latitude')
        axes[1, 1].set_title('Observation Locations')
        
        # 6. Bird count distribution
        axes[1, 2].hist(df['bird_count'], bins=20, color=self.colors[4], alpha=0.7)
        axes[1, 2].set_xlabel('Bird Count')
        axes[1, 2].set_ylabel('Frequency')
        axes[1, 2].set_title('Bird Count Distribution')
        
        plt.tight_layout()
        plt.savefig('data_overview.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def plot_feature_importance(self, importance_df, top_n=15):
        """Plot feature importance"""
        print("🎯 Creating feature importance visualization...")
        
        plt.figure(figsize=(12, 8))
        top_features = importance_df.head(top_n)
        
        bars = plt.barh(range(len(top_features)), top_features['importance'], color=self.colors[0])
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Feature Importance')
        plt.title(f'Top {top_n} Most Important Features')
        plt.gca().invert_yaxis()
        
        # Add value labels on bars
        for i, bar in enumerate(bars):
            width = bar.get_width()
            plt.text(width + 0.01, bar.get_y() + bar.get_height()/2, 
                    f'{width:.3f}', ha='left', va='center')
        
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def plot_model_performance(self, evaluation_results):
        """Plot model performance metrics"""
        print("📈 Creating model performance visualization...")
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # 1. Confusion Matrix
        cm = evaluation_results['confusion_matrix']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0])
        axes[0].set_title('Confusion Matrix')
        axes[0].set_xlabel('Predicted')
        axes[0].set_ylabel('Actual')
        
        # 2. Performance Metrics
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        values = [
            evaluation_results['accuracy'],
            evaluation_results['classification_report']['1']['precision'],
            evaluation_results['classification_report']['1']['recall'],
            evaluation_results['classification_report']['1']['f1-score']
        ]
        
        bars = axes[1].bar(metrics, values, color=self.colors)
        axes[1].set_title('Model Performance Metrics')
        axes[1].set_ylabel('Score')
        axes[1].set_ylim(0, 1)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{value:.3f}', ha='center', va='bottom')
        
        # 3. Prediction Probabilities (if available)
        if evaluation_results['probabilities'] is not None:
            axes[2].hist(evaluation_results['probabilities'], bins=20, alpha=0.7, color=self.colors[2])
            axes[2].set_title('Prediction Probabilities')
            axes[2].set_xlabel('Probability')
            axes[2].set_ylabel('Frequency')
        else:
            axes[2].text(0.5, 0.5, 'Probabilities\nNot Available', 
                        ha='center', va='center', transform=axes[2].transAxes)
            axes[2].set_title('Prediction Probabilities')
        
        plt.tight_layout()
        plt.savefig('model_performance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def plot_weather_analysis(self, df):
        """Analyze weather patterns and bird activity"""
        print("🌤️ Creating weather analysis visualization...")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Wind speed vs bird activity
        wind_bins = pd.cut(df['wind_speed'], bins=5)
        wind_activity = df.groupby(wind_bins)['bird_count'].mean()
        axes[0, 0].bar(range(len(wind_activity)), wind_activity.values, color=self.colors[0])
        axes[0, 0].set_title('Average Bird Count by Wind Speed')
        axes[0, 0].set_xlabel('Wind Speed Range')
        axes[0, 0].set_ylabel('Average Bird Count')
        axes[0, 0].set_xticks(range(len(wind_activity)))
        axes[0, 0].set_xticklabels([f'{x.left:.1f}-{x.right:.1f}' for x in wind_activity.index], rotation=45)
        
        # 2. Temperature vs bird activity
        temp_bins = pd.cut(df['temperature'], bins=5)
        temp_activity = df.groupby(temp_bins)['bird_count'].mean()
        axes[0, 1].bar(range(len(temp_activity)), temp_activity.values, color=self.colors[1])
        axes[0, 1].set_title('Average Bird Count by Temperature')
        axes[0, 1].set_xlabel('Temperature Range (°C)')
        axes[0, 1].set_ylabel('Average Bird Count')
        axes[0, 1].set_xticks(range(len(temp_activity)))
        axes[0, 1].set_xticklabels([f'{x.left:.1f}-{x.right:.1f}' for x in temp_activity.index], rotation=45)
        
        # 3. Time of day vs weather conditions
        time_weather = df.groupby('time_of_day').agg({
            'wind_speed': 'mean',
            'temperature': 'mean'
        })
        axes[1, 0].plot(time_weather.index, time_weather['wind_speed'], marker='o', label='Wind Speed', color=self.colors[2])
        axes[1, 0].set_title('Average Weather Conditions by Time of Day')
        axes[1, 0].set_xlabel('Time of Day')
        axes[1, 0].set_ylabel('Wind Speed (m/s)')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        ax2 = axes[1, 0].twinx()
        ax2.plot(time_weather.index, time_weather['temperature'], marker='s', label='Temperature', color=self.colors[3])
        ax2.set_ylabel('Temperature (°C)')
        
        # 4. Season vs weather patterns
        season_weather = df.groupby('season').agg({
            'wind_speed': 'mean',
            'temperature': 'mean',
            'bird_count': 'mean'
        })
        
        x = np.arange(len(season_weather))
        width = 0.25
        
        axes[1, 1].bar(x - width, season_weather['wind_speed'], width, label='Wind Speed', color=self.colors[0])
        axes[1, 1].bar(x, season_weather['temperature'], width, label='Temperature', color=self.colors[1])
        axes[1, 1].bar(x + width, season_weather['bird_count'], width, label='Bird Count', color=self.colors[2])
        
        axes[1, 1].set_title('Weather and Bird Activity by Season')
        axes[1, 1].set_xlabel('Season')
        axes[1, 1].set_ylabel('Average Value')
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels(season_weather.index)
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.savefig('weather_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def plot_prediction_insights(self, df, predictions, probabilities=None):
        """Visualize prediction insights and patterns"""
        print("🔮 Creating prediction insights visualization...")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Add predictions to dataframe
        df_with_preds = df.copy()
        df_with_preds['prediction'] = predictions
        if probabilities is not None:
            df_with_preds['probability'] = probabilities
        
        # 1. Prediction distribution by time of day
        time_preds = df_with_preds.groupby('time_of_day')['prediction'].mean()
        axes[0, 0].bar(time_preds.index, time_preds.values, color=self.colors[0])
        axes[0, 0].set_title('Average Prediction by Time of Day')
        axes[0, 0].set_ylabel('Average Prediction')
        axes[0, 0].set_ylim(0, 1)
        
        # 2. Prediction distribution by season
        season_preds = df_with_preds.groupby('season')['prediction'].mean()
        axes[0, 1].bar(season_preds.index, season_preds.values, color=self.colors[1])
        axes[0, 1].set_title('Average Prediction by Season')
        axes[0, 1].set_ylabel('Average Prediction')
        axes[0, 1].set_ylim(0, 1)
        
        # 3. Weather conditions vs predictions
        if probabilities is not None:
            scatter = axes[1, 0].scatter(df_with_preds['wind_speed'], df_with_preds['temperature'], 
                                        c=df_with_preds['probability'], cmap='viridis', alpha=0.6)
            axes[1, 0].set_xlabel('Wind Speed (m/s)')
            axes[1, 0].set_ylabel('Temperature (°C)')
            axes[1, 0].set_title('Prediction Probabilities by Weather')
            plt.colorbar(scatter, ax=axes[1, 0])
        
        # 4. Prediction confidence distribution
        if probabilities is not None:
            axes[1, 1].hist(probabilities, bins=20, alpha=0.7, color=self.colors[2])
            axes[1, 1].set_xlabel('Prediction Probability')
            axes[1, 1].set_ylabel('Frequency')
            axes[1, 1].set_title('Prediction Confidence Distribution')
        else:
            axes[1, 1].text(0.5, 0.5, 'Probabilities\nNot Available', 
                           ha='center', va='center', transform=axes[1, 1].transAxes)
            axes[1, 1].set_title('Prediction Confidence Distribution')
        
        plt.tight_layout()
        plt.savefig('prediction_insights.png', dpi=300, bbox_inches='tight')
        plt.show()
