import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import os

# ==========================================
# 1. 경로 설정
# ==========================================
# (1) 원본 베이스 모델 (허깅페이스 ID)
BASE_MODEL_ID = "beomi/KoAlpaca-Polyglot-5.8B"

# (2) 아까 학습해서 생긴 LoRA 폴더 (코랩에 있는 폴더명)
LORA_ADAPTER_DIR = "../final_polyglot_koalpaca_model"

# (3) 합체된 모델을 저장할 폴더 이름
MERGED_MODEL_DIR = "./my_final_koalpaca_merged"

print("🚀 모델 병합을 시작합니다... (약 5~10분 소요)")

# ==========================================
# 2. 베이스 모델 로드 (메모리 절약을 위해 CPU로 로드)
# ==========================================
print("⏳ 베이스 모델 로드 중...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    torch_dtype=torch.float16,
    device_map="cpu"  # ★ 중요: 합칠 때는 GPU 말고 CPU 메모리를 씁니다.
)

# ==========================================
# 3. LoRA 어댑터 합체 (Merge)
# ==========================================
print("➕ LoRA 어댑터 결합 중...")
model = PeftModel.from_pretrained(base_model, LORA_ADAPTER_DIR)

# ★ 여기가 핵심! (가중치를 영구적으로 합침)
model = model.merge_and_unload()

print("✅ 병합 완료!")

# ==========================================
# 4. 최종 모델 저장
# ==========================================
print(f"💾 '{MERGED_MODEL_DIR}' 폴더에 저장 중...")
model.save_pretrained(MERGED_MODEL_DIR)

# 토크나이저도 같이 저장해야 함
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
tokenizer.save_pretrained(MERGED_MODEL_DIR)

print("🎉 저장 완료!")

# ==========================================
# 5. ZIP으로 압축 (서버 전송용)
# ==========================================
print("📦 ZIP 압축 중...")
# !zip -r my_final_model.zip $MERGED_MODEL_DIR

print(f"\n✅ 모든 작업 끝! 파일 목록에서 'my_final_model.zip'을 다운로드해서 서버로 옮기세요.")