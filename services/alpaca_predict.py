import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

# ==========================================
# 1. 설정 및 경로
# ==========================================
base_model_id = "beomi/KoAlpaca-Polyglot-5.8B"
adapter_path = "/home/thkang/teamProject/app/final_polyglot_koalpaca_model"  # 방금 저장된 폴더 경로

print(f"📂 모델 로드 중... (어댑터: {adapter_path})")

# ==========================================
# 2. 모델 로드 (메모리 터짐 방지: 4비트 설정 필수!)
# ==========================================
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

# 1) 베이스 모델 로드
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    quantization_config=bnb_config,
    device_map="auto"
)

# 2) 학습된 LoRA 어댑터 합치기
model = PeftModel.from_pretrained(
    base_model,
    adapter_path,
    local_files_only=True,  # 이 옵션이 로컬 경로 사용을 명시합니다.
    is_trainable=False
)
model.eval() # 평가 모드 전환

# 3) 토크나이저 로드 및 설정 최적화
tokenizer = AutoTokenizer.from_pretrained(adapter_path)
tokenizer.pad_token = tokenizer.eos_token # KoAlpaca 모델을 위한 설정
model.config.pad_token_id = tokenizer.eos_token_id # 모델 패딩 ID 설정

print("✅ 모델 로드 완료!") 

# ==========================================
# 3. 추론(테스트) 함수 정의
# ==========================================
def summarize_news(text: str):

    prompt = f"""###지시:
LoRA 학습 기준과 너가 학습한 데이터를 바탕으로 한국어 뉴스를 쉬운 표현으로 1-2문장으로 요약해줘.

###입력:
{text}

###응답:
"""

    # 1) 토크나이징
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=2048
    )

    # 2) KoAlpaca/Polyglot에서는 token_type_ids 필요 없음
    inputs.pop("token_type_ids", None)

    # 3) 텐서를 GPU로 이동
    for k in inputs:
        inputs[k] = inputs[k].to(model.device)

    # 4) 생성
    outputs = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_new_tokens=200,
        temperature=0.7,
        repetition_penalty=1.15,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id
    )

    # 5) 디코딩
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


