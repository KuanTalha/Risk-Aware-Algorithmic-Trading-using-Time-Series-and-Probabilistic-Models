import pandas as pd
import numpy as np
import yfinance as yf
import requests
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class MarketDataFetcher:
    """Fetches and processes market data from multiple sources"""
    
    def __init__(self):
        self.data = None
        
    def fetch_yahoo_data(self, symbol='BTC-USD', period='1y'):
        """Fetch data from Yahoo Finance"""
        try:
            ticker = yf.Ticker(symbol)
            data = ticker.history(period=period)
            return data
        except Exception as e:
            print(f"Error fetching Yahoo data: {e}")
            return None
    
    def fetch_binance_data(self, symbol='BTCUSDT', interval='1d', limit=365):
        """Fetch data from Binance API"""
        try:
            url = 'https://api.binance.com/api/v3/klines'
            params = {
                'symbol': symbol,
                'interval': interval,
                'limit': limit
            }
            response = requests.get(url, params=params)
            data = response.json()
            
            df = pd.DataFrame(data, columns=[
                'timestamp', 'open', 'high', 'low', 'close', 'volume',
                'close_time', 'quote_asset_volume', 'number_of_trades',
                'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume', 'ignore'
            ])
            
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df.set_index('timestamp', inplace=True)
            
            # Convert to numeric
            numeric_columns = ['open', 'high', 'low', 'close', 'volume']
            for col in numeric_columns:
                df[col] = pd.to_numeric(df[col])
                
            return df[numeric_columns]
        except Exception as e:
            print(f"Error fetching Binance data: {e}")
            return None
    
    def clean_and_engineer_features(self, data):
        """Clean data and create technical indicators"""
        if data is None:
            return None
            
        df = data.copy()
        
        # Handle missing values
        df = df.dropna()
        
        # Price features
        df['returns'] = df['close'].pct_change()
        df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
        
        # Technical indicators
        df['sma_20'] = df['close'].rolling(window=20).mean()
        df['sma_50'] = df['close'].rolling(window=50).mean()
        df['volatility'] = df['returns'].rolling(window=20).std()
        
        # RSI
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # Bollinger Bands
        df['bb_upper'] = df['sma_20'] + (df['close'].rolling(window=20).std() * 2)
        df['bb_lower'] = df['sma_20'] - (df['close'].rolling(window=20).std() * 2)
        
        # Volume indicators
        if 'volume' in df.columns:
            df['volume_sma'] = df['volume'].rolling(window=20).mean()
            df['volume_ratio'] = df['volume'] / df['volume_sma']
        
        return df.dropna()
    
    def get_processed_data(self, symbol='BTC-USD', source='yahoo'):
        """Get cleaned and processed market data"""
        if source == 'yahoo':
            raw_data = self.fetch_yahoo_data(symbol)
        elif source == 'binance':
            raw_data = self.fetch_binance_data(symbol.replace('-', ''))
        else:
            raw_data = self.fetch_yahoo_data(symbol)
            
        self.data = self.clean_and_engineer_features(raw_data)
        return self.data

if __name__ == "__main__":
    # Test the data fetcher
    fetcher = MarketDataFetcher()
    data = fetcher.get_processed_data('BTC-USD')
    print("Market Data Sample:")
    print(data.tail())
    print(f"\nData shape: {data.shape}")
    print(f"Columns: {list(data.columns)}")