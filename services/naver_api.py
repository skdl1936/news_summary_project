import os 
import requests
from dotenv import load_dotenv
from bs4 import BeautifulSoup
# import aiohttp
# import asyncio
from services.sentiment_predict import predict_sentiment
from services.alpaca_predict import summarize_news

load_dotenv()



# 네이버 뉴스 링크인지 검사
def is_naver_news(url: str) -> bool:
    if not url:
        return False
    return url.startswith('https://n.news.naver.com') or url.startswith('https://news.naver.com')

# 응답 추출하기
def extract_response(text: str):
    if "###응답:" in text:
        return text.split("###응답:")[-1].strip()
    return text.strip()



# HTML 파일 크롤링
def get_news_content(url: str) -> str:
    try:
        headers={
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'
        }

        res = requests.get(url, headers = headers)
        res.raise_for_status()

        soup = BeautifulSoup(res.text, 'lxml' )
        # print(soup)
        
        content = None
        
        # 1) PC 뉴스 구조
        if not content:
            content = soup.select_one("#newsct_article")

        # 2) 또 다른 변형 구조
        if not content:
            content = soup.select_one(".newsct_body")

        # 3) 그래도 못 찾으면 빈 문자열
        if not content:
            return ""
        
        text = content.get_text(separator='\n', strip=True)
        return text
        
    except Exception as e:
        print('크롤링 에러: ', e)
        return ''


# 사용자에게 키워드 받아서 naver_news에 전달 후 반환 
def fetch_news(query="", count=10):
    idx = 1
    client_id = os.getenv("NAVER_CLIENT_ID")
    client_secret = os.getenv('NAVER_CLIENT_PWD')

    if query.strip() == "":
        query = '경제'
    
    url = 'https://openapi.naver.com/v1/search/news.json'
    
    collected = [] #네이버 뉴스만 모아둘 리스트
    start = 1 # API start 번호


    while len(collected) < count:
        headers = {
            'X-Naver-Client-Id' : client_id,
            'X-Naver-Client-Secret': client_secret
        }

        params = {
            'query' : query,
            'display': 10,
            'start': start,
            'sort': 'date'
        }

        res = requests.get(url, headers=headers, params=params)
        data = res.json()

        items = data.get('items', [])

        if not items:
            break
        
        # 네이버 뉴스API 검사 단계
        for item in items:
            title = item.get('title')
            link = item.get('link')
            pubDate = item.get('pubDate')
            description = item.get('description')
            # 네이버 뉴스 링크인지 검사
            if is_naver_news(link):
                content = get_news_content(link)
                
                # 네이버 뉴스가 맞으면 추가하는데 이때 요약 후 감정분류까지해서 추가예정(summary,Mood)
                summary = summarize_news(description)
                summary_result = extract_response(summary)
                sentiment_result = predict_sentiment(summary_result)
                
                collected.append({
                    'id': idx,
                    'title': title,
                    "link": link,
                    "pubDate": pubDate,
                    "content" : content,
                    'summary': summary_result,
                    'mood': sentiment_result
                })
                
                idx += 1
                
                if len(collected) == count:
                    break
            
        start += 10
    return collected




if __name__ == "__main__":
    print(fetch_news())
    # print(get_news_content('https://n.news.naver.com/article/007/0000008062?cds=news_media_pc&type=editn'))