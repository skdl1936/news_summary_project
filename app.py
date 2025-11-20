from flask import Flask,request, jsonify
from flask_cors import CORS
from services.stockUtil import get_stock_info, get_search_stocks_list
from services.naver_api import fetch_news
from services.text_utils import get_word_frequency, frequency_to_json
# from services.sentiment_predict import predict_sentiment
from services.yfinance_real_stock import get_price_and_change


app = Flask(__name__)
CORS(app)

# 메인 화면에서 뉴스 리스트를 출력하는 API
@app.get('/news/list')
def search_news_list():
    keyword = request.args.get('keyword', '').strip()
    news_list = fetch_news(keyword)
    
    return jsonify({
        'keyword': keyword,
        'count': len(news_list),
        'news': news_list
    })

# 검색한 종목명을 필터링해서 반환
@app.get('/stocks/info')
def stock_info():
    query = request.args.get('stocksName', '').strip()
    
    if query == "":
        return jsonify([])
    
    data = get_search_stocks_list(query)
    
    return data

@app.get('/wordcloud')
def word_cloud():
    # 뉴스 제목으로 본문 가져오기
    title = request.args.get('title', '').strip()
    content = fetch_news(title)[0]['content']
    
    # 워드 빈도수 계산 및 JSON 변환
    word_freq = get_word_frequency(content, top_n=30)    
    word_freq_json = frequency_to_json(word_freq)
    
    return jsonify({
        'word_frequency': word_freq_json
    })

# 실시간 주가 가져오기
@app.get('/stock/price')
def real_time_stock_price():
    stock_name = request.args.get('stockName', '').strip()
    if stock_name == "":
        return jsonify({"error": "파라미터 넣어주세요."})
    
    result = get_price_and_change(stock_name)
    
    if result is None:
        return jsonify({"error": "해당 종목이 없습니다."})
    
    return jsonify(result)

# 상세 종목 정보 가져오기
@app.get('/stock/details')
def stock_details():
    stock_code = request.args.get('stockCode', '').strip()
    if stock_code == "":
        return jsonify({"error": "파라미터 넣어주세요."})

    result = get_stock_info(stock_code)

    if result is None:
        return jsonify({"error": "해당 종목이 없습니다."})

    return jsonify(result)  

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=65003)