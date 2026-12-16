# Part 4. 비전-언어 모델 VLM (약 3주)

**목표:** 이미지를 토큰으로 바꾸는 방법(ViT), 이미지와 텍스트를 같은 공간에 정렬하는 방법(CLIP),
그리고 LLM에 비전 인코더를 붙이는 방법(LLaVA)을 직접 구현하고, 최신 VLM 논문을 읽고 재현한다.

**마무리 프로젝트:** 미니 LLaVA 구현 + 최신 VLM 논문 1편을 골라 핵심 아이디어 재현

## Part 4 공통 자료

- 📝 Bordes et al., *An Introduction to Vision-Language Modeling* (2024, arXiv:2405.17247): VLM 전반 서베이
- 📝 Hugging Face 블로그, *Vision Language Models Explained*
- 💻 Hugging Face **nanoVLM** (github.com/huggingface/nanoVLM): 순수 PyTorch로 된 작은 VLM 구현

---

## 레슨 목록

### 4.1 Vision Transformer · `01_vit.ipynb` (예정)
- **배우는 것:** 패치 임베딩, [CLS] 토큰, 위치 임베딩, CNN과의 귀납 편향 차이
- **논문:** Dosovitskiy et al., *An Image is Worth 16x16 Words (ViT)* (2020, arXiv:2010.11929)
- **추가 읽기:** He et al., *Masked Autoencoders Are Scalable Vision Learners (MAE)* (2021, arXiv:2111.06377)
- **연습문제:** 패치 분할을 `reshape`/conv 두 방식으로 구현, Part 3의 트랜스포머 블록을 재사용해 ViT 조립, CIFAR-10에서 ResNet과 비교

### 4.2 CLIP과 대조 학습 · `02_clip.ipynb` (예정)
- **배우는 것:** 대조 학습(InfoNCE), 이미지-텍스트 임베딩 공간, zero-shot 분류, sigmoid 손실
- **논문:** Radford et al., *Learning Transferable Visual Models From Natural Language Supervision (CLIP)* (2021, arXiv:2103.00020) · Zhai et al., *Sigmoid Loss for Language Image Pre-Training (SigLIP)* (2023, arXiv:2303.15343)
- **연습문제:** CLIP 손실과 SigLIP 손실 직접 구현, 미니 CLIP 학습, 사전학습 CLIP으로 zero-shot 분류

### 4.3 VLM 아키텍처의 흐름 · `03_vlm_architectures.ipynb` (예정)
- **배우는 것:** 세 가지 연결 방식: cross-attention(Flamingo), Q-Former(BLIP-2), 단순 projector(LLaVA)
- **논문:**
  - Alayrac et al., *Flamingo* (2022, arXiv:2204.14198)
  - Li et al., *BLIP-2* (2023, arXiv:2301.12597)
  - Liu et al., *Visual Instruction Tuning (LLaVA)* (2023, arXiv:2304.08485)
- **연습문제:** gated cross-attention 블록과 Q-Former의 학습 가능한 쿼리 구현, 세 방식의 학습 파라미터 수 비교

### 4.4 미니 LLaVA 구현 · `04_mini_llava.ipynb` (예정)
- **배우는 것:** 고정된 비전 인코더 + projector + 언어모델, 2단계 학습(정렬 사전학습 → 지시 튜닝), 이미지 토큰 삽입
- **논문:** Liu et al., *Improved Baselines with Visual Instruction Tuning (LLaVA-1.5)* (2023, arXiv:2310.03744)
- **연습문제:** 이미지 토큰을 텍스트 시퀀스에 끼워 넣는 collate 함수, MLP projector 학습, 이미지 캡셔닝 데모

### 4.5 최신 VLM 논문 읽기와 재현 (캡스톤) · `05_capstone.ipynb` (예정)
- **배우는 것:** 동적 해상도, 비디오 입력, 위치 인코딩 확장 등 최신 기법
- **후보 논문 (택1):**
  - Wang et al., *Qwen2-VL* (2024, arXiv:2409.12191): 동적 해상도, M-RoPE
  - Beyer et al., *PaliGemma* (2024, arXiv:2407.07726)
  - Deitke et al., *Molmo and PixMo* (2024, arXiv:2409.17146)
  - 그 시점의 Hugging Face Papers 화제작
- **연습문제:** 논문 노트 작성 → 핵심 모듈 1개 구현 → 미니 LLaVA에 붙여 효과 측정
