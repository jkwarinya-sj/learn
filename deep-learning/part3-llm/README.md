# Part 3. 트랜스포머 기반 LLM (약 5주)

**목표:** 토크나이저부터 GPT, 그리고 현대 LLM(LLaMA 계열)의 구성 요소까지 직접 구현하고,
LoRA로 파인튜닝할 수 있다.

**마무리 프로젝트:** 밑바닥부터 만든 미니 LLaMA를 작은 데이터셋으로 사전학습하고, LoRA로 지시 따르기 파인튜닝

## Part 3 공통 자료

- 📺 Andrej Karpathy, *Neural Networks: Zero to Hero* (makemore 시리즈, *Let's build GPT*, *Let's build the GPT Tokenizer*, *Let's reproduce GPT-2 (124M)*)
- 📘 Sebastian Raschka, *Build a Large Language Model (From Scratch)* (Manning, 2024) (한국어판 있음)
- 🎓 Stanford **CS224n** (NLP), **CS336** *Language Modeling from Scratch*
- 📝 Jay Alammar, *The Illustrated Transformer* · Harvard NLP, *The Annotated Transformer*
- 📺 3Blue1Brown, *Neural Networks* 5~7편 (GPT, 어텐션, MLP)

---

## 레슨 목록

### 3.1 토큰화 · `01_tokenization.ipynb` (예정)
- **배우는 것:** 문자/단어/서브워드 토큰화, BPE 알고리즘, 특수 토큰, 한국어 토큰화의 특징
- **논문:** Sennrich et al., *Neural Machine Translation of Rare Words with Subword Units* (2015, arXiv:1508.07909)
- **자료:** Karpathy *Let's build the GPT Tokenizer* · github.com/karpathy/minbpe
- **연습문제:** BPE 학습·인코딩·디코딩 직접 구현, `tiktoken`과 결과 비교

### 3.2 언어모델 기초 · `02_language_model.ipynb` (예정)
- **배우는 것:** bigram 모델, 임베딩, MLP 언어모델, perplexity, 샘플링(temperature, top-k)
- **논문:** Bengio et al., *A Neural Probabilistic Language Model* (JMLR, 2003)
- **자료:** Karpathy makemore 1~2편
- **연습문제:** 카운트 기반 bigram → 신경망 bigram, MLP LM, temperature/top-k 샘플링 구현

### 3.3 RNN과 어텐션의 등장 · `03_rnn_attention.ipynb` (예정)
- **배우는 것:** RNN, 기울기 소실, LSTM 개요, seq2seq, 어텐션이 왜 나왔나
- **논문:** Bahdanau et al., *Neural Machine Translation by Jointly Learning to Align and Translate* (2014, arXiv:1409.0473)
- **자료:** Christopher Olah, *Understanding LSTM Networks* (블로그, 2015)
- **연습문제:** RNN 셀 직접 구현, 문자 단위 RNN, 어텐션 가중치 시각화

### 3.4 Attention Is All You Need · `04_transformer.ipynb` (예정)
- **배우는 것:** scaled dot-product attention, 인과 마스크, multi-head, 위치 인코딩, LayerNorm, residual, FFN
- **논문:** Vaswani et al., *Attention Is All You Need* (2017, arXiv:1706.03762)
- **연습문제:** 어텐션을 반복문 버전 → 행렬 버전으로 구현, 마스크 구현, 멀티헤드 shape 변환 (`view`/`transpose`), `F.scaled_dot_product_attention`과 결과 비교

### 3.5 미니 GPT · `05_mini_gpt.ipynb` (예정)
- **배우는 것:** decoder-only 구조, 학습 루프, 텍스트 생성, 가중치 공유
- **논문:** Radford et al., *Language Models are Unsupervised Multitask Learners (GPT-2)* (2019) · Brown et al., *Language Models are Few-Shot Learners (GPT-3)* (2020, arXiv:2005.14165)
- **자료:** Karpathy *Let's build GPT* · github.com/karpathy/nanoGPT
- **연습문제:** GPT 블록 조립, 셰익스피어/한국어 소설 데이터로 학습, 파라미터 수 손계산

### 3.6 현대 LLM의 구성 요소 · `06_modern_llm.ipynb` (예정)
- **배우는 것:** RMSNorm, RoPE, SwiGLU, Grouped-Query Attention, KV cache, 스케일링 법칙
- **논문:**
  - Touvron et al., *LLaMA* (2023, arXiv:2302.13971)
  - Zhang & Sennrich, *Root Mean Square Layer Normalization* (2019, arXiv:1910.07467)
  - Su et al., *RoFormer: Rotary Position Embedding* (2021, arXiv:2104.09864)
  - Shazeer, *GLU Variants Improve Transformer* (2020, arXiv:2002.05202)
  - Ainslie et al., *GQA* (2023, arXiv:2305.13245)
  - Hoffmann et al., *Training Compute-Optimal LLMs (Chinchilla)* (2022, arXiv:2203.15556)
- **연습문제:** GPT를 LLaMA 구조로 개조(RMSNorm, RoPE, SwiGLU), KV cache로 생성 속도 비교, 마무리 프로젝트용 사전학습

### 3.7 파인튜닝과 LoRA · `07_finetuning_lora.ipynb` (예정)
- **배우는 것:** 지시 따르기 학습(SFT), chat 템플릿, 손실 마스킹, LoRA
- **논문:** Hu et al., *LoRA* (2021, arXiv:2106.09685) · Ouyang et al., *InstructGPT* (2022, arXiv:2203.02155)
- **연습문제:** LoRA 레이어 직접 구현, 프롬프트 부분 손실 마스킹, Hugging Face 소형 모델에 LoRA 적용

### 3.8 정렬(Alignment) 맛보기 · `08_alignment.ipynb` (예정)
- **배우는 것:** RLHF의 흐름, 보상 모델, DPO
- **논문:** Rafailov et al., *Direct Preference Optimization* (2023, arXiv:2305.18290)
- **연습문제:** DPO 손실 함수 구현, 선호 데이터로 작은 모델 학습 전후 비교
