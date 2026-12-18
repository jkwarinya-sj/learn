# 딥러닝 학습 로드맵: 수학 기초부터 VLM 논문 구현까지

> **최종 목표:** 최신 논문을 읽고, 핵심 아이디어를 직접 코드로 구현할 수 있는 수준
> **대상:** 파이썬은 조금 알고, 머신러닝/딥러닝은 처음인 학습자
> **방식:** 레슨마다 노트북 1개 = **개념 설명 → 직접 구현 → 연습문제(자동 채점)**

진행 상황은 [PROGRESS.md](PROGRESS.md)에 기록합니다. 논문 읽는 법은 [PAPER_READING.md](PAPER_READING.md)에 따로 정리했습니다.

---

## 전체 구성

```
Part 1. 수학과 딥러닝 기초  ──▶  Part 2. CNN 비전 모델  ──▶  Part 3. 트랜스포머 LLM  ──▶  Part 4. VLM
 (선형대수·미적분·확률,        (합성곱, ResNet,           (토큰화, 어텐션, GPT,        (ViT, CLIP,
  역전파, PyTorch)              학습 안정화 기법)           LLaMA 구조, LoRA)             LLaVA 구현)
     약 4주                        약 3주                      약 5주                        약 3주
```

| Part | 주제 | 레슨 수 | 마무리 프로젝트 | 상세 |
|------|------|--------|----------------|------|
| 1 | 수학과 딥러닝 기초 | 8 | NumPy만으로 MNIST 95% 이상 | [part1-math](part1-math/README.md) |
| 2 | CNN 기반 비전 모델 | 6 | ResNet 논문의 CIFAR-10 실험 재현 | [part2-vision](part2-vision/README.md) |
| 3 | 트랜스포머 기반 LLM | 8 | 밑바닥부터 미니 LLaMA 학습 + LoRA 파인튜닝 | [part3-llm](part3-llm/README.md) |
| 4 | 비전-언어 모델(VLM) | 5 | 미니 LLaVA 구현, 최신 VLM 논문 1편 재현 | [part4-vlm](part4-vlm/README.md) |

> Part 1이 "수학"만이 아니라 신경망·역전파·PyTorch까지 다루는 이유: Part 2부터는 이 도구들을 당연히 쓴다고 가정하기 때문입니다.

## 노트북 사용법

각 노트북은 같은 형식입니다.

1. **학습 목표**: 이 노트북을 마치면 할 수 있는 것
2. **참고 자료**: 노트북 전/후에 보면 좋은 영상·책·논문
3. **개념 + 구현 예제**: 실행하면서 읽는 본문
4. **연습문제**: `# TODO` 부분을 채우고 실행하면 `assert`로 자동 채점됩니다
5. **정리**: 3줄 요약을 `notes/`에 직접 써보기

정답은 각 Part의 `solutions/` 폴더에 있습니다. **최소 20분은 혼자 고민한 뒤에** 열어보세요.

### 실행 환경

| Part | 권장 환경 |
|------|----------|
| 1 | 로컬 CPU로 충분 (`pip install numpy matplotlib jupyter`) |
| 2 | 로컬 CPU도 가능하지만 Google Colab 무료 GPU 권장 |
| 3–4 | **GPU 필요**. Google Colab(T4) 또는 Kaggle Notebooks |

Part 3부터는 `pip install torch`가 필요합니다. Colab에는 기본 설치되어 있습니다.

## 학습 원칙

1. **shape를 항상 출력하라**: 딥러닝 버그의 절반은 shape 문제입니다.
2. **먼저 손으로, 그다음 라이브러리로**: 직접 만들어 본 것만 진짜로 이해한 것입니다.
3. **작게 시작해서 과적합부터**: 데이터 몇 개도 못 외우는 모델은 버그가 있는 것입니다.
4. **논문은 매 Part마다 직접 읽는다**: 레슨에 걸린 원 논문을 [PAPER_READING.md](PAPER_READING.md)의 방법으로 읽고, 구현과 비교합니다.

## 전 과정 공통 참고 자료

| 종류 | 자료 | 비고 |
|------|------|------|
| 책 | Simon Prince, *Understanding Deep Learning* (2023) | 무료 PDF: udlbook.github.io. 그림이 좋고 최신 내용까지 다룸 |
| 책 | Zhang et al., *Dive into Deep Learning* | 무료: d2l.ai. PyTorch 코드가 함께 있음 (한국어판 있음) |
| 책 | Goodfellow, Bengio, Courville, *Deep Learning* (2016) | 무료: deeplearningbook.org. 이론 레퍼런스 |
| 책 | 사이토 고키, 『밑바닥부터 시작하는 딥러닝』 1·2권 | Part 1–3 한국어 보조 교재 |
| 영상 | Andrej Karpathy, *Neural Networks: Zero to Hero* | Part 1, 3의 핵심 동반 영상 |
| 영상 | 3Blue1Brown, *Neural Networks* 시리즈 | 직관 잡기 |
| 강의 | Stanford CS231n (비전), CS224n (NLP), CS336 (LLM 밑바닥부터) | 강의 노트와 과제가 공개되어 있음 |

commit test
