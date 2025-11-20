import torch
import torch.nn.functional as F
from transformers import BertForSequenceClassification
from kobert_tokenizer import KoBERTTokenizer

# 경로 설정
save_path = "./my_financial_kobert_best"
model = BertForSequenceClassification.from_pretrained(save_path)
tokenizer = KoBERTTokenizer.from_pretrained(save_path)

# 감정 예측 함수
def predict_sentiment(sentence):
    
    # 추론모드로 switchinig
    model.eval()
    
    # 토크나이저 역할: 토큰 분해, 숫자 변환, 128길이에 맞춰 패딩, 긴문장 128 기준으로 자르기, pytorch 텐서로 변환
    inputs = tokenizer(sentence, return_tensors="pt", padding="max_length", truncation=True, max_length=128)
    
    # 모델 추론
    with torch.no_grad():
        outputs = model(**inputs)

    # 소프트맥스 확률 계산하여 긍정/부정/중립 확률로 변환
    probs = F.softmax(outputs.logits, dim=-1)
    
    # 가장 높은 확률 선택
    score, predicted_idx = torch.max(probs, dim=-1)

    # 라벨 변환
    labels_map = {0: "중립", 1: "긍정(호재)", 2: "부정(악재)"}
    result = labels_map[predicted_idx.item()]
    
    
    score = str(round(score.item() * 100,2)) + "%"
    
    print(f"문장: {sentence}")
    print(f"결과: {result} (확신도: {score})")
    print("-" * 30)
    
    return {
        "label": result,
        "score": score
    }
    

    
    
if __name__ == "__main__":
    test_sentences = [
        "이 회사의 실적이 매우 좋아졌다.",
        "주가가 급락하여 투자자들이 큰 손실을 입었다.",
        "시장이 안정세를 보이고 있다."
    ]
    
    for sentence in test_sentences:
        predict_sentiment(sentence)