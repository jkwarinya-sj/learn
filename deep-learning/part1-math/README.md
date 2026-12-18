# Part 1. 수학과 딥러닝 기초 (약 4주)

**목표:** 딥러닝 논문에 나오는 수식(행렬곱, 그래디언트, 확률, 손실 함수)을 읽을 수 있고,
라이브러리 없이 신경망을 만들어 학습시킬 수 있다.

**마무리 프로젝트:** NumPy만으로 만든 MLP로 MNIST 테스트 정확도 95% 이상

## Part 1 공통 자료

- 📺 3Blue1Brown, *Essence of Linear Algebra* / *Essence of Calculus* (유튜브, 한국어 자막)
- 📘 Deisenroth, Faisal, Ong, *Mathematics for Machine Learning* (2020), 무료 PDF: mml-book.github.io
- 📘 『밑바닥부터 시작하는 딥러닝』 1권, 1~5장
- 📺 Andrej Karpathy, *The spelled-out intro to neural networks and backpropagation: building micrograd*

---

## 레슨 목록

### 1.1 NumPy와 선형대수 · [`01_linear_algebra.ipynb`](01_linear_algebra.ipynb)
- **배우는 것:** 배열과 shape, 브로드캐스팅, 벡터화, 내적과 노름, 행렬곱, 전치, "행렬 = 변환"이라는 관점
- **자료:** 3Blue1Brown *Essence of Linear Algebra* 1~4, 9편 · MML 2장 · d2l.ai 2.1–2.3절
- **연습문제:** 반복문 없이 내적 구현, 코사인 유사도, 행렬곱 직접 구현, 배치 행렬곱 shape 맞히기, 쌍별 거리 행렬(브로드캐스팅)

### 1.1b 보충 연습: axis와 브로드캐스팅 · [`01b_broadcasting_practice.ipynb`](01b_broadcasting_practice.ipynb)
- **대상:** 1.1의 문제 5(쌍별 거리), 문제 6(표준화)이 어려웠다면
- **배우는 것:** `axis`/`keepdims`로 행별·열별 계산, `None`으로 "모든 쌍" 계산, for문을 벡터화 코드로 옮기는 순서
- **자료:** NumPy 공식 문서 *Broadcasting* · VanderPlas, *Python Data Science Handbook* 2장
- **연습문제 12개:** 행별 평균 빼기, min-max 정규화, L2 정규화, 소프트맥스, shape 퀴즈, 덧셈표, 1차원 거리표, 맨해튼 거리, 코사인 유사도 행렬, 최근접 이웃, k-평균, 메모리 효율적인 거리 행렬

### 1.2 미분과 그래디언트 · [`02_calculus_gradient.ipynb`](02_calculus_gradient.ipynb)
- **배우는 것:** 도함수, 수치 미분, 편미분과 그래디언트 벡터, 연쇄법칙, 행렬 미분의 shape 규칙
- **자료:** 3Blue1Brown *Essence of Calculus* 1~4편 · MML 5장 · CS231n "Derivatives, Backpropagation, and Vectorization" 노트
- **연습문제:** 중앙차분 수치 미분, 그래디언트 체크, 연쇄법칙 손계산, `y = Wx`의 그래디언트 유도와 검증

### 1.3 확률과 정보이론 · `03_probability.ipynb` (예정)
- **배우는 것:** 확률분포, 기댓값·분산, 최대우도추정(MLE), 엔트로피, 교차 엔트로피, KL 발산
- **자료:** MML 6장 · *Deep Learning* 3장 · StatQuest "Maximum Likelihood" / "Entropy"
- **연습문제:** 동전 MLE, 엔트로피 계산, 교차 엔트로피 = 음의 로그우도 확인, KL의 비대칭성

### 1.4 경사하강법과 선형회귀 · `04_gradient_descent.ipynb` (예정)
- **배우는 것:** 손실 함수, 경사하강법, 학습률, 미니배치 SGD, 정규방정식과 비교
- **자료:** 『밑바닥』 4장 · d2l.ai 3장 · Sebastian Ruder, *An overview of gradient descent optimization algorithms* (2016, arXiv:1609.04747)
- **연습문제:** 선형회귀를 GD로 학습, 학습률별 손실 곡선 비교, 미니배치 구현

### 1.5 로지스틱·소프트맥스 회귀 · `05_classification.ipynb` (예정)
- **배우는 것:** 시그모이드, 소프트맥스, 교차 엔트로피 그래디언트, 수치 안정성(log-sum-exp)
- **자료:** d2l.ai 4장 · CS231n "Linear Classification" 노트
- **연습문제:** 안정적인 softmax 구현, 소프트맥스+CE 그래디언트 유도, 2D 데이터 결정경계 그리기

### 1.6 신경망과 역전파 · `06_mlp_backprop.ipynb` (예정)
- **배우는 것:** 퍼셉트론과 XOR, MLP, 활성화 함수, 계산 그래프와 역전파, 가중치 초기화
- **자료:** 3Blue1Brown *Neural Networks* 1~4편 · 『밑바닥』 5장 · Rumelhart, Hinton, Williams, *Learning representations by back-propagating errors* (Nature, 1986)
- **연습문제:** XOR 풀기, 2층 MLP 순전파·역전파 직접 구현, 그래디언트 체크로 검증

### 1.7 자동미분 엔진 만들기 · `07_autograd.ipynb` (예정)
- **배우는 것:** `Value` 객체, 위상 정렬, `backward()`, 연산자 오버로딩 (micrograd 방식)
- **자료:** Karpathy *building micrograd* 영상 + github.com/karpathy/micrograd
- **연습문제:** `tanh`, `exp`, 나눗셈 연산 추가, 만든 엔진으로 작은 MLP 학습

### 1.8 PyTorch 기초와 MNIST · `08_pytorch_mnist.ipynb` (예정)
- **배우는 것:** 텐서, autograd, `nn.Module`, `DataLoader`, 표준 학습 루프, 평가
- **자료:** PyTorch 공식 튜토리얼 "Learn the Basics" · d2l.ai 5장
- **연습문제:** NumPy MLP로 MNIST 95%(마무리 프로젝트) → 같은 모델을 PyTorch로 재구현해 결과 비교
