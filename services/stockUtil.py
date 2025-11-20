import pandas as pd
import json
from flask import jsonify

df = pd.read_csv('./data/stock_name_code.csv', encoding='cp949')

# 컬럼명 정리(공백제거)
df.columns = df.columns.str.strip()

df['단축코드'] = df['단축코드'].astype(str).str.zfill(6)

df.rename(columns={'단축코드': 'code', '한글 종목약명': 'name'}, inplace=True)

# 검색한 종목명을 필터링해서 반환
def get_search_stocks_list(query=""):
    if query.strip() == "":
        return []
    
    
    result = df[df['name'].astype(str).str.startswith(query)]
    result_json = result[['code', 'name']].to_dict(orient='records')

    return result_json[:10]

# 단축코드 기반 종목 정보
def get_stock_info(stock_code):
    if stock_code.strip() == "":
        return None
    
    stock_code = str(stock_code).strip()
    
    result = df[df['code'].astype(str).str.strip() == stock_code]
    
    if len(result) == 0:
        return None
    
    # 코드랑 일치하는 전체 행 반환 dict로 반환
    return result.iloc[0].to_dict()


if __name__ == "__main__":
    print(get_stock_info("005930"))
    
    
    