import re
from collections import Counter

# 불용어
STOPWORDS = set([
    '의', '가', '이', '은', '들', '는', '좀', '잘', '걍', '과', '도', '를', '으로', '자',
    '에', '와', '한', '하다', '하다', '있다', '되다', '그', '것', '하다', '수', '등',
    '같다', '되다', '때', '지금', '년', '가다', '오다', '말', '더', '아니다',
    '하다', '않다', '받다', '보다', '주다', '알다', '우리', '때문', '그렇다', '그리고',
    "있다","하다","되다","그리고","하지만","그는","그녀는","이런","저런","것","수"
])

# 한글 기반 단어 토큰화
def tokenize_korea(text: str):
    # 한글과 공백을 제외한 모든 문자 제거
    text = re.sub(r'[^가-힣\s]', '', text)
    
    # 공백 기준으로 단어 토큰화
    tokens = text.split()
    
    # 불용어 제거 및 길이 1 이하 단어 제거
    tokens = [token for token in tokens if token not in STOPWORDS and len(token) > 1]
    
    return tokens

#단어 빈도수 계산
def get_word_frequency(text: str, top_n=20):
    tokens = tokenize_korea(text)
    
    frequency = [
        word for word in tokens
        if word not in STOPWORDS and len(word) > 1
    ]
    
    counter = Counter(frequency)
    return counter.most_common(top_n)


def frequency_to_json(freq_list):
    return [
        {"word": word, "count": count}
        for word, count in freq_list
    ]
