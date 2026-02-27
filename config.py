import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# API Configuration
EBIRD_API_KEY = os.getenv("EBIRD_API_KEY", "YOUR_EBIRD_API_KEY")
WEATHER_API_KEY = os.getenv("WEATHER_API_KEY", "YOUR_WEATHER_API_KEY")
WEATHER_API_URL = "https://weather.visualcrossing.com/VisualCrossingWebServices/rest/services/timeline"

# Windmill Location (Example: Rajasthan, India)
LAT, LNG = 26.2389, 73.0243
RADIUS = 10  # km
DAYS_BACK = 30
BATCH_SIZE = 7

# Model Configuration
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 3
OPTUNA_TRIALS = 50

# Feature Configuration
FEATURES = ['time_of_day', 'season', 'wind_speed', 'wind_deg', 'temperature', 'lat', 'lng']
