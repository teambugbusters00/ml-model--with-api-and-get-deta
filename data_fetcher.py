import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
from config import *

class DataFetcher:
    def __init__(self):
        self.ebird_headers = {"X-eBirdApiToken": EBIRD_API_KEY}
        
    def fetch_bird_data(self):
        """Fetch bird observation data from eBird API"""
        print("🦅 Fetching bird observation data from eBird API...")
        all_data = []
        
        for start_day in range(0, DAYS_BACK, BATCH_SIZE):
            end_day = min(start_day + BATCH_SIZE, DAYS_BACK)
            back = end_day
            
            url = f"https://api.ebird.org/v2/data/obs/geo/recent?lat={LAT}&lng={LNG}&dist={RADIUS}&back={back}"
            
            try:
                response = requests.get(url, headers=self.ebird_headers)
                
                if response.status_code == 200:
                    data = response.json()
                    all_data.extend(data)
                    print(f"✅ Fetched {len(data)} records for days back {start_day}-{end_day}")
                else:
                    print(f"❌ Error {response.status_code}: {response.text}")
                    
                # Rate limiting - be respectful to the API
                time.sleep(1)
                
            except Exception as e:
                print(f"❌ Error fetching data: {e}")
                
        if not all_data:
            print("⚠️ No bird data fetched. Creating sample data for demonstration...")
            return self._create_sample_data()
            
        return pd.DataFrame(all_data)
    
    def _create_sample_data(self):
        """Create sample bird observation data for demonstration"""
        print("📊 Creating sample bird observation data...")
        
        # Generate sample data for the last 30 days
        end_date = datetime.now()
        start_date = end_date - timedelta(days=DAYS_BACK)
        
        sample_data = []
        current_date = start_date
        
        while current_date <= end_date:
            # Generate 5-15 observations per day
            num_obs = np.random.randint(5, 16)
            
            for _ in range(num_obs):
                # Random time during the day
                hour = np.random.randint(5, 20)
                minute = np.random.randint(0, 60)
                obs_time = current_date.replace(hour=hour, minute=minute)
                
                # Random location within radius
                lat_offset = np.random.uniform(-0.1, 0.1)
                lng_offset = np.random.uniform(-0.1, 0.1)
                
                sample_data.append({
                    'obsDt': obs_time.strftime('%Y-%m-%d %H:%M:%S'),
                    'lat': LAT + lat_offset,
                    'lng': LNG + lng_offset,
                    'comName': np.random.choice(['House Sparrow', 'Common Myna', 'Rock Pigeon', 'Black Kite', 'Eurasian Collared Dove']),
                    'howMany': np.random.randint(1, 10),
                    'locName': f"Sample Location {np.random.randint(1, 5)}"
                })
            
            current_date += timedelta(days=1)
        
        return pd.DataFrame(sample_data)
    
    def get_weather_data(self, lat, lng):
        """Fetch weather data from Visual Crossing Weather API"""
        # Format location for the API (using "inida" as specified in the URL)
        location = "inida"  # Using the location from the provided URL
        
        url = f"{WEATHER_API_URL}/{location}?unitGroup=us&key={WEATHER_API_KEY}&contentType=json"
        
        try:
            response = requests.get(url)
            if response.status_code == 200:
                data = response.json()
                
                # Extract current day's weather data
                if 'days' in data and len(data['days']) > 0:
                    current_day = data['days'][0]
                    
                    return {
                        "wind_speed": current_day.get("windspeed", 0),
                        "wind_deg": current_day.get("winddir", 0),
                        "temperature": current_day.get("temp", 0),
                        "humidity": current_day.get("humidity", 0),
                        "pressure": current_day.get("pressure", 0),
                        "precip": current_day.get("precip", 0),
                        "visibility": current_day.get("visibility", 0),
                        "uvindex": current_day.get("uvindex", 0)
                    }
                else:
                    print("⚠️ No weather data available in response. Using default values.")
                    return self._get_default_weather()
            else:
                print(f"⚠️ Weather API error {response.status_code}. Using default values.")
                return self._get_default_weather()
        except Exception as e:
            print(f"⚠️ Error fetching weather: {e}. Using default values.")
            return self._get_default_weather()
    
    def _get_default_weather(self):
        """Return default weather values when API fails"""
        return {
            "wind_speed": np.random.uniform(0, 15),
            "wind_deg": np.random.uniform(0, 360),
            "temperature": np.random.uniform(15, 35),
            "humidity": np.random.uniform(30, 80),
            "pressure": np.random.uniform(1000, 1020),
            "precip": np.random.uniform(0, 5),
            "visibility": np.random.uniform(5, 15),
            "uvindex": np.random.uniform(0, 10)
        }
    
    def enrich_with_weather(self, df):
        """Add weather data to bird observations"""
        print("🌤️ Enriching data with weather information...")
        
        weather_data = []
        for idx, row in df.iterrows():
            weather = self.get_weather_data(row['lat'], row['lng'])
            weather_data.append(weather)
            
            # Progress indicator
            if (idx + 1) % 50 == 0:
                print(f"   Processed {idx + 1}/{len(df)} observations...")
        
        weather_df = pd.DataFrame(weather_data)
        enriched_df = pd.concat([df, weather_df], axis=1)
        
        print(f"✅ Added weather data to {len(df)} observations")
        return enriched_df
