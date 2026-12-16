# Part 2. CNN 기반 비전 모델 (약 3주)

**목표:** 고전 CNN 논문(LeNet, AlexNet, VGG, ResNet)의 구조를 직접 구현하고,
학습을 안정시키는 기법들이 *왜* 필요한지 실험으로 확인한다.

**마무리 프로젝트:** ResNet 논문(He et al., 2015)의 CIFAR-10 실험(Figure 6: plain 망 vs ResNet, 깊이별 오차) 재현

## Part 2 공통 자료

- 🎓 Stanford **CS231n** *Deep Learning for Computer Vision* 강의 노트와 과제 (cs231n.github.io)
- 📘 *Understanding Deep Learning* 10~11장 · d2l.ai 7~8장
- 📝 Andrej Karpathy, *A Recipe for Training Neural Networks* (블로그, 2019)

---

## 레슨 목록

### 2.1 합성곱의 원리 · `01_convolution.ipynb` (예정)
- **배우는 것:** 필터, stride, padding, 출력 크기 공식, 파라미터 공유, receptive field, im2col
- **자료:** CS231n "Convolutional Neural Networks" 노트 · Dumoulin & Visin, *A guide to convolution arithmetic for deep learning* (arXiv:1603.07285)
- **연습문제:** NumPy로 conv2d/maxpool 구현, 엣지 검출 필터, 출력 shape 계산, `torch.nn.functional.conv2d`와 결과 비교

### 2.2 첫 CNN: LeNet · `02_lenet.ipynb` (예정)
- **배우는 것:** Conv-ReLU-Pool 패턴, MNIST/CIFAR-10 학습, 특징 맵 시각화
- **논문:** LeCun et al., *Gradient-Based Learning Applied to Document Recognition* (1998)
- **연습문제:** LeNet-5 구현, MLP와 파라미터 수·정확도 비교, 첫 층 필터 시각화

### 2.3 학습 안정화 기법 · `03_training_tricks.ipynb` (예정)
- **배우는 것:** 가중치 초기화, BatchNorm, Dropout, Momentum/Adam, 학습률 스케줄, weight decay
- **논문:**
  - He et al., *Delving Deep into Rectifiers* (2015, arXiv:1502.01852): He 초기화
  - Ioffe & Szegedy, *Batch Normalization* (2015, arXiv:1502.03167)
  - Srivastava et al., *Dropout* (JMLR, 2014)
  - Kingma & Ba, *Adam* (2014, arXiv:1412.6980)
  - Loshchilov & Hutter, *Decoupled Weight Decay Regularization (AdamW)* (2017, arXiv:1711.05101)
- **연습문제:** BatchNorm 순전파·역전파 직접 구현, 초기화별 활성값 분포 비교, 옵티마이저 수렴 비교

### 2.4 깊은 망과 ResNet · `04_resnet.ipynb` (예정)
- **배우는 것:** AlexNet → VGG의 흐름, 깊어질수록 학습이 안 되는 문제, 잔차 연결
- **논문:**
  - Krizhevsky et al., *ImageNet Classification with Deep CNNs (AlexNet)* (NeurIPS 2012)
  - Simonyan & Zisserman, *Very Deep Convolutional Networks (VGG)* (2014, arXiv:1409.1556)
  - He et al., *Deep Residual Learning for Image Recognition* (2015, arXiv:1512.03385)
- **연습문제:** BasicBlock/Bottleneck 구현, ResNet-20 구성, plain 망과 학습 곡선 비교

### 2.5 데이터 증강과 전이학습 · `05_transfer_learning.ipynb` (예정)
- **배우는 것:** 증강(crop, flip, Mixup, CutMix), 사전학습 모델 fine-tuning vs linear probing
- **논문:** He et al., *Bag of Tricks for Image Classification* (2018, arXiv:1812.01187) · Zhang et al., *mixup* (2017, arXiv:1710.09412)
- **연습문제:** Mixup 구현, torchvision 사전학습 ResNet으로 소량 데이터 분류, linear probing과 fine-tuning 비교

### 2.6 논문 재현 프로젝트 · `06_reproduce_resnet.ipynb` (예정)
- **목표:** ResNet 논문 4.2절의 CIFAR-10 실험 재현 (20/32/56층, plain vs residual)
- **추가 읽기:** Liu et al., *A ConvNet for the 2020s (ConvNeXt)* (2022, arXiv:2201.03545): 트랜스포머 시대의 CNN
- **연습문제:** [PAPER_READING.md](../PAPER_READING.md) 템플릿으로 ResNet 논문 노트 작성, 재현 결과와 논문 수치 비교 표
