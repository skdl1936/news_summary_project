import yfinance as yf
import pandas as pd

df = pd.read_csv('./data/stock_name_code.csv',encoding='cp949')

market_map ={
    "KOSPI": "KS",
    "KOSDAQ": "KQ",
    "KOSDAQ GLOBAL": "KQ",
}

# 티커 생성
df['market_code'] = df['시장구분'].map(market_map)
df['단축코드'] = df['단축코드'].astype(str).str.zfill(6)
df['ticker'] = df['단축코드'] + '.' + df['market_code']

# 한국어 종목명으로 티커 가져오기
def get_ticker(korean_name):
    result = df[df['한글 종목약명'] == korean_name]

    if len(result) == 0:
        return None
    
    return result.iloc[0]['ticker']

# 실시간 주가 가져오기
def get_price_and_change(stock_name):
    stock_code = get_ticker(stock_name)
    ticker = yf.Ticker(stock_code)

    # 오늘 가격(1분봉 기준 최신 데이터)
    today_data = ticker.history(period='1d', interval='1m')

    # 장중이면 최신 분봉 종가, 장 종료 후면 오늘 종가
    today_close = today_data['Close'].iloc[-1]

    # 전일 종가(일봉 2일 요청)
    prev_data = ticker.history(period='2d', interval='1d')
    prev_close = prev_data['Close'].iloc[0]

    # 등락률 계산
    change_rate = ((today_close - prev_close) / prev_close) * 100
    display_rate = f"{change_rate:+.2f}%"
    
    return {
        "name": stock_name,
        "ticker": stock_code,
        "price": float(today_close),
        "change_rate": display_rate,
        'date': today_data.index[-1].strftime('%Y-%m-%d %H:%M:%S')
    }



if __name__ == "__main__":
    print(get_price_and_change("삼성전자"))
    # print(df['ticker'])
    # print(get_ticker("삼성전자"))