# Bird Flight Prediction System for Windmill Safety

A comprehensive machine learning system that predicts bird flight patterns near windmills to enhance safety and reduce bird collisions. This end-to-end solution includes data collection, feature engineering, model training, and real-time prediction capabilities.

## 🎯 Project Overview

Wind energy is crucial for sustainable power generation, but windmills can pose risks to bird populations. This system uses machine learning to predict bird activity patterns based on environmental factors, enabling proactive windmill control to minimize bird collisions.

## 🚀 Features

- **Real-time Data Collection**: Fetches bird observation data from eBird API
- **Weather Integration**: Enriches data with weather conditions from Visual Crossing Weather API
- **Advanced Feature Engineering**: Creates comprehensive features from time, weather, and location data
- **Hyperparameter Optimization**: Uses Optuna for automated model tuning
- **Multiple ML Algorithms**: Supports Random Forest, SVM, XGBoost, and Logistic Regression
- **Comprehensive Visualization**: Generates detailed analysis plots and insights
- **Production Ready**: Includes model persistence and deployment capabilities

## 📋 Requirements

- Python 3.8+
- eBird API key
- Visual Crossing Weather API key

## 🛠️ Installation

1. **Clone the repository**:
```bash
git clone <repository-url>
cd bird-flight-prediction
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Set up environment variables**:
Create a `.env` file in the project root:
```env
EBIRD_API_KEY=your_ebird_api_key_here
WEATHER_API_KEY=your_weather_api_key_here
```

## 🔑 API Keys Setup

### eBird API
1. Visit [eBird API](https://documentation.ebird.org/)
2. Register for an account
3. Request an API key
4. Add the key to your `.env` file

### Visual Crossing Weather API
1. Visit [Visual Crossing Weather](https://weather.visualcrossing.com/)
2. Sign up for a free account
3. Get your API key
4. Add the key to your `.env` file

## 🏃‍♂️ Quick Start

Run the complete pipeline:

```bash
python main.py
```

This will:
1. Fetch bird observation data
2. Enrich with weather information
3. Preprocess and engineer features
4. Train and optimize ML models
5. Generate visualizations and reports
6. Save the trained model

## 📊 Output Files

The system generates several output files:

- `bird_prediction_model.pkl`: Trained machine learning model
- `processed_bird_data.csv`: Processed dataset with features
- `feature_importance.csv`: Feature importance rankings
- `model_results.csv`: Model performance summary
- `data_overview.png`: Data visualization plots
- `feature_importance.png`: Feature importance visualization
- `model_performance.png`: Model performance metrics
- `weather_analysis.png`: Weather pattern analysis
- `prediction_insights.png`: Prediction insights and patterns

## 🏗️ System Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   eBird API     │    │ Visual Crossing │    │   Data Fetcher  │
│   (Bird Data)   │───▶│ Weather API     │───▶│                │
└─────────────────┘    │ (Weather Data)  │    └─────────────────┘
                       └─────────────────┘              │
                                                        ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Model Output  │◀───│  Model Trainer  │◀───│ Data Preprocessor│
│   (Predictions) │    │  (Optuna/Opt)   │    │ (Feature Eng.)   │
└─────────────────┘    └─────────────────┘    └─────────────────┘
        │                       │                       │
        ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│ Visualization   │    │ Model Persistence│    │ Real-time Pred. │
│ (Analysis Plots)│    │ (Save/Load)     │    │ (Deployment)    │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## 🔧 Configuration

Edit `config.py` to customize:

- **Windmill Location**: Set `LAT` and `LNG` coordinates
- **Search Radius**: Adjust `RADIUS` in kilometers
- **Data Period**: Modify `DAYS_BACK` for historical data
- **Model Parameters**: Tune `OPTUNA_TRIALS` and other settings

## 📈 Model Performance

The system automatically evaluates multiple algorithms and selects the best performing model based on:

- **Accuracy**: Overall prediction accuracy
- **Precision**: True positive rate
- **Recall**: Sensitivity to bird presence
- **F1-Score**: Balanced precision and recall

## 🌟 Key Features

### Feature Engineering
- **Temporal Features**: Time of day, day of week, season
- **Weather Features**: Wind speed, temperature, humidity, pressure
- **Location Features**: Distance from windmill center
- **Interaction Features**: Weather condition combinations

### Model Optimization
- **Automated Tuning**: Optuna-based hyperparameter optimization
- **Cross-Validation**: Robust model evaluation
- **Ensemble Methods**: Multiple algorithm comparison

### Real-time Capabilities
- **Live Predictions**: Real-time bird activity forecasting
- **Weather Integration**: Current weather condition analysis
- **Deployment Ready**: Production-ready model serving

## 🔮 Usage Examples

### Basic Prediction
```python
from main import predict_bird_activity
from model_trainer import ModelTrainer
from data_preprocessor import DataPreprocessor

# Load trained model
trainer = ModelTrainer()
model = trainer.load_model('bird_prediction_model.pkl')

# Current weather data
weather_data = {
    'wind_speed': 5.2,
    'wind_deg': 180,
    'temperature': 25.0,
    'humidity': 65,
    'pressure': 1013
}

# Make prediction
prediction, probability = predict_bird_activity(model, preprocessor, weather_data)
print(f"Bird Activity: {'High' if prediction else 'Low'}")
print(f"Confidence: {probability:.2%}")
```

### Custom Location
```python
# Update configuration for different windmill location
LAT, LNG = 40.7128, -74.0060  # New York coordinates
RADIUS = 15  # 15km search radius

# Run pipeline with new location
python main.py
```

## 🚨 Windmill Safety Integration

The system can be integrated with windmill control systems:

1. **Real-time Monitoring**: Continuous bird activity prediction
2. **Automated Response**: Automatic windmill shutdown during high-risk periods
3. **Alert System**: Notifications for windmill operators
4. **Data Logging**: Historical collision prevention records

## 📚 API Documentation

### DataFetcher Class
- `fetch_bird_data()`: Retrieves bird observations from eBird
- `enrich_with_weather()`: Adds weather data to observations

### DataPreprocessor Class
- `prepare_features()`: Complete feature engineering pipeline
- `split_data()`: Training/testing data split

### ModelTrainer Class
- `optimize_hyperparameters()`: Optuna-based optimization
- `train_best_model()`: Trains optimized model
- `evaluate_model()`: Comprehensive model evaluation

### BirdFlightVisualizer Class
- `plot_data_overview()`: Data exploration visualizations
- `plot_model_performance()`: Model evaluation plots
- `plot_weather_analysis()`: Weather pattern analysis

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- eBird for bird observation data
- Visual Crossing Weather for weather data
- Optuna for hyperparameter optimization
- Scikit-learn for machine learning algorithms

## 📞 Support

For questions or support:
- Create an issue in the repository
- Contact the development team
- Check the documentation

---

**Note**: This system is designed for research and development purposes. For production deployment, additional testing and validation are recommended.
