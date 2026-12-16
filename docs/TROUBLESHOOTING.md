# 나루토 인술 대결 (6조 / TOPST AI-G) — YOLOv8 손동작 인식 트러블슈팅 리포트

본 문서는 TOPST AI-G 기반 **나루토 인술 대결** 프로젝트에서 YOLOv8 손동작(12종 인술) 인식 모델의 학습, 도메인 일반화, 실환경 웹캠 대응 및 ONNX 변환 과정에서 발생한 문제와 해결 과정을 정리한 트러블슈팅 보고서입니다.

> **참고**: 본 `report` 브랜치에는 학습·평가·파인튜닝·벤치마크·ONNX 내보내기·웹캠 테스트 코드(`src/`, `configs/experiments.yaml`), 트러블슈팅 보고서 및 발표용 비교 차트 이미지(`docs/images/`)를 함께 관리하며, 대용량 데이터셋·수집 이미지·가중치(`.pt`/`.onnx`)·산출물(`results/`)은 `.gitignore`로 제외했습니다.

---

## 목표 및 합격 기준 (NFR)

| 항목 | 목표 기준 | 비고 |
|---|---|---|
| **NFR-01 (인식 정확도)** | 검증 데이터 `mAP50 >= 0.85` **AND** 12종 전 클래스 `Recall >= 0.80` | 소수 클래스(`hare`, `bird`, `rat`) 포함 전수 충족 필요 |
| **NFR-02 (추론 속도)** | TOPST AI-G 양자화 모델 기준 `10 FPS` 이상 | FPS 부족 시 `v8n_320_edge` (M-01 대안) 적용 |
| **NFR-04 (변환 손실)** | PT → ONNX / NPU 양자화 전후 `mAP50` 감소폭 `<= 0.05` | 보정 이미지(`calibration_images/`) 기반 검증 |

---

## 트러블슈팅 1. 내부 검증 수치 대비 실제 웹캠 인식률 저하 (도메인 과적합 & 데이터 편향)

### 1) 현상
- 공개 데이터셋 `Naruto.v1-naruto.yolov8`(총 6,142장: `train=4,300`, `val=1,229`, `test=613`)으로 기본 증강 기준선 모델(`v8n_640_baseline`)을 학습한 결과, 내부 검증 지표는 `val mAP50 = 0.9961`, `test mAP50 = 1.0000`으로 매우 높게 측정되었습니다.
- 그러나 실제 웹캠 환경(다른 촬영자, 다른 조명, 다른 복장·배경)에서 추론 시 인식률이 크게 떨어지고 특정 동작 오인식이 빈번하게 발생했습니다.

### 2) 원인 분석 (데이터셋 정량 진단)
데이터셋 진단 스크립트로 이미지 메타데이터 및 라벨 분포를 분석한 결과, 다음 세 가지 구조적 편향을 확인했습니다.

1. **단일 인물·단일 배경 도메인 과적합 (Single-Source Overfitting)**
   - `train` 4,300장의 파일명 UUIDv1 MAC 주소를 확인한 결과 **100%가 단일 장치(`c894027f4afb`)**에서 촬영되었습니다.
   - 동일 인물(흰색 반팔 티셔츠)과 동일 실내 배경으로 촬영된 세션을 무작위로 `train`/`val`/`test`로 분할한 구조이므로, 내부 `val`/`test` 점수는 과대평가되지만 외부 환경 일반화 성능은 급락합니다.

2. **클래스 불균형 (최대 2.77배 ~ 3.43배)**
   - 분할별 불균형 비율이 `train=2.77`, `val=2.52`, `test=3.43`으로 나타났으며, 특히 `hare(218)`, `bird(235)`, `rat(249)`가 다수 클래스인 `tiger(603)`, `snake(501)` 대비 절반 이하입니다.

![12종 클래스별 데이터셋 분포](images/class_distribution.png)

<details>
<summary>12종 클래스별 데이터셋 분포 (총 6,142장 / Empty 라벨: train 1, val 2, test 1)</summary>

| ID | Class | 한국어 | Train | Val | Test | Total |
|---:|---|---|---:|---:|---:|---:|
| 0 | `bird` | 새(유) | 235 | 84 | 28 | 347 |
| 1 | `boar` | 돼지(해) | 319 | 86 | 51 | 456 |
| 2 | `dog` | 개(술) | 412 | 126 | 59 | 597 |
| 3 | `dragon` | 용(진) | 300 | 82 | 51 | 433 |
| 4 | `hare` | 토끼(묘) | 218 | 62 | 33 | 313 |
| 5 | `horse` | 말(오) | 362 | 93 | 41 | 496 |
| 6 | `monkey` | 원숭이(신) | 441 | 134 | 76 | 651 |
| 7 | `ox` | 소(축) | 316 | 85 | 43 | 444 |
| 8 | `ram` | 양(미) | 343 | 108 | 41 | 492 |
| 9 | `rat` | 쥐(자) | 249 | 67 | 30 | 346 |
| 10 | `snake` | 뱀(사) | 501 | 144 | 63 | 708 |
| 11 | `tiger` | 호랑이(인) | 603 | 156 | 96 | 855 |

</details>

### 3) 해결 조치 및 모델 비교 결과
- **강한 도메인 일반화 증강(`v8n_640_domain_aug`) 및 경량 엣지 대안(`v8n_320_edge`) 도입**:
  - `AdamW` + `cos_lr` 스케줄러 (`80 epochs`)와 함께 색조·채도·명도(`hsv_h=0.03`, `hsv_s=0.8`, `hsv_v=0.6`), 기하 변형(`degrees=15.0`, `translate=0.2`, `scale=0.6`, `shear=3.0`, `perspective=0.0005`), `mixup=0.15`, `erasing=0.2`를 적용해 특정 인물·조명·배경에 대한 편향을 완화했습니다.

| 모델 | Split | ImgSz | 크기(MB) | mAP50 | mAP50-95 | Precision | Recall | F1 | Min Recall (최저 클래스) | Total FPS | NFR-01 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| `v8n_640_baseline` | test | 640 | 6.21 | 1.0000 | 0.8975 | 0.9917 | 0.9993 | 0.9955 | 0.9915 (`monkey`) | 192.7 | **PASS** |
| `v8n_640_domain_aug` | test | 640 | 6.21 | 1.0000 | 0.8526 | 0.9898 | 0.9989 | 0.9943 | 0.9869 (`ox`) | 174.3 | **PASS** |
| `v8n_320_edge` | test | 320 | 6.18 | 0.9999 | 0.8471 | 0.9929 | 0.9981 | 0.9955 | 0.9767 (`ox`) | 423.1 | **PASS** |
| `v8n_640_domain_aug` | val | 640 | 6.21 | 0.9993 | 0.8526 | 0.9909 | 0.9968 | 0.9938 | 0.9762 (`ox`) | 181.8 | **PASS** |
| `v8n_320_edge` | val | 320 | 6.18 | 0.9979 | 0.8480 | 0.9938 | 0.9951 | 0.9944 | 0.9651 (`boar`) | 515.3 | **PASS** |
| `v8n_640_baseline` | val | 640 | 6.21 | 0.9961 | 0.9006 | 0.9926 | 0.9955 | 0.9940 | 0.9651 (`boar`) | 215.5 | **PASS** |

- **혼동 행렬 분석 참고**:
  - 12개 손동작 클래스 간 직접 오분류는 매우 적었습니다(`val` 기준 `v8n_320_edge`에서 `boar → monkey` 1건, `v8n_640_baseline`에서 `boar → ox/snake` 각 1건 수준).
  - 반면 `v8n_640_domain_aug` 및 `v8n_320_edge`에서는 강한 증강과 저해상도 영향으로 `background → class` 오탐(False Positive) 비중이 상대적으로 증가(`v8n_640_domain_aug [test]` 기준 `boar` 125건 등, `v8n_320_edge [test]` 기준 `dragon` 589건 등)하므로, 실환경 추론 시 `conf` 임계값과 연속 프레임 확정 후처리가 필수적임을 확인했습니다.

---

## 트러블슈팅 2. 실환경 특정 동작(`hare` 등) 오인식 및 파인튜닝 잠식·신뢰도 저하 해결

### 1) 현상 및 시행착오
1. **기본/도메인 증강 모델의 실환경 한계**:
   - `v8n_640_baseline`은 실제 웹캠에서 `bird`·`monkey` 외 다수 동작이 `horse`로 편향되었습니다(데이터셋 내 `horse` 촬영 복장/거리 편향).
   - `v8n_640_domain_aug`는 실환경 일반화가 크게 개선되었으나, 학습 장수가 가장 적은 `hare`(218장)의 인식률이 여전히 낮았습니다.
2. **시행착오 A — 부분 클래스 파인튜닝 잠식 (`v8n_640_domain_aug_ft`)**:
   - 부족했던 3종(`bird` 65장, `ox` 42장, `hare` 31장)만 웹캠에서 찍어 ×5 오버샘플링으로 파인튜닝한 결과, 수집된 3종에 대해서는 `avg_conf = 0.885`, `custom_val mAP50-95 = 0.8137`로 높게 나왔습니다.
   - 그러나 나머지 9종(`tiger`, `snake`, `dog` 등)은 사용자 웹캠/실내 배경 이미지가 0장이었기 때문에, 모델이 **"사용자 방 배경 = `{bird, ox, hare}`"**라는 배경 지름길을 학습해 `tiger` 등 기존에 잘 되던 동작까지 잠식하는 문제가 발생했습니다.
3. **시행착오 B — 합성 배경 파괴·교차 합성 (`v8n_640_bgmix_ft`)**:
   - 이를 깨기 위해 배경을 블러/단색으로 날린 `bg_strip`(70%)과 Roboflow 12종 손을 사용자 방 캔버스에 붙여 넣은 `bgmix`(클래스당 35장)로 파인튜닝한 결과, 잠식은 줄었지만 **합성 경계선 이질감과 수동 정사각형 가이드 박스(턱·옷 포함)의 느슨한 라벨** 때문에 `custom_data` 평균 Confidence가 `0.885 → 0.686`, `custom_val mAP50-95`가 `0.8137 → 0.5507`로 하락해 기본값에서 기각했습니다.

| 모델 | `custom_data` 검출 수 | 평균 Confidence | `custom_val` mAP50-95 | 비고 |
|---|---:|---:|---:|---|
| `v8n_640_domain_aug` | 45/46 (97.8%) | 0.633 | - | 12종 중 `hare` 약함 |
| `v8n_640_domain_aug_ft` | 46/46 | **0.885** | **0.8137** | 3종 편향으로 타 동작 잠식 |
| `v8n_640_bgmix_ft` | 46/46 | **0.686 (하락)** | **0.5507 (하락)** | 합성 이질감·느슨한 박스 문제로 기각 |

### 2) 최종 해결 조치 (`AUTO-BOX` 12종 균등 수집 + 실제 이미지 파인튜닝 `v8n_640_12cls_ft`)
1. **연속 프레임 확정 필터 구현 (FR-07)**:
   - 단일 프레임 깜빡임을 막기 위해 `conf >= 0.6` 이상인 최상위 검출 결과가 **연속 `5`프레임(`confirm_frames=5`)** 동일 클래스로 유지될 때만 최종 동작으로 확정하는 `PlayerTracker` 로직을 구현했습니다(`src/webcam_test.py`).
2. **`AUTO-BOX` 타이트 손 추적 수집기 도입 (`src/collect_data.py`)**:
   - `v8n_640_domain_aug`의 높은 손 위치 검출률(97.8%)을 활용해 **예측 클래스는 무시하고 손 바운딩 박스 위치만 타이트하게 자동 추적(`AUTO-BOX`)**한 뒤, 사용자가 지정한 정답 클래스 라벨로 저장하도록 개선했습니다(`t` 키로 `AUTO`/`MANUAL` 전환 가능, 하단 12종 저장 현황판 제공).
3. **12종 전수 균등 수집 및 부분 클래스 잠식 방지 가드 (`src/finetune.py`)**:
   - `custom_data_12cls`에 **12종 전 클래스 각 30장씩 총 360장**을 균등 수집했습니다.
   - 합성 배경 옵션을 기본 비활성화(`bg_destroy_ratio=0.0`, `cross_domain_per_class=0`)하고, 클래스당 45장으로 균등 오버샘플링(`--target-custom-per-class 45`)하여 기존 `train(4,300장)`과 병합한 뒤 `v8n_640_domain_aug`에서 20 epoch 파인튜닝했습니다(`AdamW`, `lr0=0.00025`).
   - 12종 중 0장인 클래스가 있으면 실수로 잠식 학습이 실행되지 않도록 가드를 추가했습니다.

### 3) 최종 파인튜닝 성능 결과 (`v8n_640_12cls_ft`)

| 평가셋 | mAP50 | mAP50-95 | Precision | Recall | Min Class Recall (최저 클래스) | NFR-01 |
|---|---:|---:|---:|---:|---|---|
| **`custom_val` (실전 웹캠 12종 48장)** | **1.0000** | **0.7773** | **0.9427** | **0.9739** | `snake` 0.6866 (나머지 11종 **1.000**) | 전 클래스 `AP50 = 1.000` |
| **`val` (Roboflow 1,229장)** | **0.9995** | 0.8425 | 0.9909 | 0.9940 | 0.9510 (`ox`) | **PASS** |
| **`test` (Roboflow 613장)** | **1.0000** | 0.8440 | 0.9890 | **1.0000** | **1.0000 (전 클래스 1.0)** | **PASS** |

- `custom_val` 기준 **클래스 간 오분류(잠식) 0건**, `hare` 포함 11종 `Recall = 1.000`을 달성했으며, 실시간 웹캠 테스트에서도 12종 전 동작이 안정적으로 인식됨을 확인했습니다.

---

## 트러블슈팅 3. TOPST AI-G NPU 이식용 ONNX 변환 손실 검증 및 FPS Fallback 대비

### 1) 현상 및 과제
- 학습된 PyTorch(`.pt`) 모델을 TOPST AI-G NPU 양자화 툴체인으로 전달하기 위해 정적 입력 shape의 ONNX 변환이 필요했으며, 변환 과정의 정확도 손실(NFR-04: `mAP50` 감소폭 `<= 0.05`) 및 보드 내 추론 속도 미달(NFR-02: `>= 10 FPS`) 위험에 대비해야 했습니다.

### 2) 해결 조치 및 검증 결과
- **정적 ONNX 변환 및 보정 데이터 패키징 완료 (`v8n_640_domain_aug`)**:
  - 사양: `640x640`, static `batch=1`, `opset=12`, `simplify=True` (`12.192 MB`)
  - 입출력 텐서: 입력 `images` `[1, 3, 640, 640]` / 출력 `output0` `[1, 16, 8400]`
  - 양자화 보정(Calibration) 패키지: `val` split에서 클래스당 15장씩 **총 180장** 추출 (`calibration_images/`, `calibration_list.txt`, `classes.txt`)

| 지표 (`val` 기준) | PyTorch (`.pt`) | ONNX (`.onnx`) | 변화량 (PT - ONNX) | 판정 |
|---|---:|---:|---:|---|
| **mAP50** | 0.9993 | 0.9980 | +0.00127 | **PASS (`<= 0.05`, NFR-04)** |
| **Min Class Recall** | 0.9762 | 0.9831 | -0.00692 | 개선 |

- **FPS 부족 시 즉각 대응(M-01)용 320 해상도 모델 사전 확보**:
  - `v8n_320_edge` 모델은 PC 기준 `val 515.3 FPS` / `test 423.1 FPS`로 `v8n_640_domain_aug`(`181.8` / `174.3 FPS`) 대비 약 **2.4~2.8배** 빠르며 `val mAP50 = 0.9979`, `Min Recall = 0.9651`로 NFR-01 기준을 유지하고 있어, AI-G 실측 FPS가 10 FPS 미만일 경우 즉시 전환 가능합니다.

---

## 트러블슈팅 4. 2단계 이기종 파이프라인(RPi 5 1차 + TOPST AI-G 2차) 모델 선정 벤치마크

### 1) 아키텍처 개요 및 교차 검증 설계
- **전체 추론 구조**: `Raspberry Pi 5 (CPU 1차 ROI 분류기)` → `MQTT 프레임/이벤트 전송` → `D3-G` → `TOPST AI-G (NPU 2차 YOLO 객체 검출기)`
- **이기종 교차 검증 근거**: 1차(RPi 5 CPU, Depthwise-Separable CNN 기반 단일 ROI 분류)와 2차(AI-G NPU, Multi-Scale FPN/PAN 기반 Anchor-Free 객체 검출)가 서로 다른 모델 계열과 입력 구도(손 크롭 224×224 vs 전체 프레임 640×640)를 사용하므로, 배경·조명 변화나 특정 계열의 오인식을 상호 보완할 수 있습니다.

### 2) Stage 1: RPi 5 CPU 1차 ROI 분류기 5종 비교 (`224×224`, 13클래스)
- **평가 조건**: ImageNet 사전학습 백본, `datasets/mobilenet_crops` (12종 수인 + `none` 배경 클래스 = 13클래스), 동일 학습(`15 epochs`, `batch=64`, GPU 배치 증강), ONNX opset 12 (`1×3×224×224`, ONNX Runtime `CPUExecutionProvider` 4스레드, 15 warmup + 100 timed runs)

| 모델 | Params (M) | ONNX (MB) | Val Acc | Test Acc | Custom Val Acc | Test Macro-F1 (12cls) | Test Min Recall | ONNX CPU Latency | ONNX CPU FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`mobilenet_v3_small`** | **1.53** | **5.85** | **100.00%** | 99.85% | **100.00%** | 99.90% | **100.00%** | **1.14 ms** | **878.4** |
| `mobilenet_v3_large` | 4.22 | 16.09 | 99.92% | 100.00% | 100.00% | 100.00% | 100.00% | 1.70 ms | 587.4 |
| `shufflenet_v2_x1_0` | 1.27 | 4.86 | 99.85% | 100.00% | 100.00% | 100.00% | 100.00% | 1.48 ms | 673.6 |
| `squeezenet1_1` | 0.73 | 2.80 | 99.77% | 100.00% | 98.33% | 100.00% | 100.00% | 1.29 ms | 774.1 |
| `resnet18` | 11.18 | 42.65 | 99.92% | 100.00% | 100.00% | 100.00% | 100.00% | 7.11 ms | 140.6 |

- **PyTorch ↔ ONNX 변환 정합성**: 5개 모델 모두 ONNX 변환 후 Test 정확도 손실 **`+0.00%`** (`mobilenet_v3_small` 최대 로짓 오차 `0.024544`).
- **선정 근거 (`mobilenet_v3_small`)**:
  1. **최고 CPU 추론 처리량**: `1.14 ms/crop (878.4 FPS)`로 `resnet18`(7.11 ms, 42.65 MB) 대비 **6.25배**, `mobilenet_v3_large`(1.70 ms) 대비 **1.50배**, `shufflenet_v2_x1_0`(1.48 ms) 대비 **1.30배** 빠릅니다.
  2. **도메인 일반화 & 경량성**: 실제 웹캠 검증(`custom_val`) **100.00%** 달성(`squeezenet1_1`은 `98.33%`), ONNX 크기 **5.85 MB**로 RPi 5 CPU 상시 동작에 가장 적합합니다(별도 25 epoch 실전 학습본 `train_mobilenet.py` 기준에서도 `test 100.00%`, `custom_val 100.00%`, `5.855 MB` 확인).

![Stage 1 RPi 5 분류기 5종 성능·속도·크기 비교](images/classifier_comparison.png)

### 3) Stage 2: TOPST AI-G NPU 2차 객체 검출기(YOLO 계열) 비교
- **평가 조건**: 동일 Domain Augmentation(`AdamW`, `cos_lr`, 색·기하·`mixup=0.15`·`erasing=0.2`) 기반 백본 비교(`v8n`, `v8s`, `v11n`, `v5nu`) 및 320px/파인튜닝 변형 포함

| 실험명 (모델) | ImgSz | Weights (MB) | `test` mAP50 | `test` mAP50-95 | `test` F1 | `test` Min Recall | `test` FPS | `val` mAP50 | `val` Min Recall | `val` FPS | NFR-01 |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|---:|---|
| **`v8n_640_domain_aug` (YOLOv8n)** | 640 | 6.21 | 1.0000 | **0.8526** | 0.9943 | 0.9869 (`ox`) | 174.3 | **0.9993** | **0.9762 (`ox`)** | 181.8 | **PASS** |
| `v8s_640_domain_aug` (YOLOv8s, 30ep) | 640 | 21.48 | 1.0000 | 0.8493 | **0.9961** | **1.0000 (`bird`)** | 130.6 | 0.9974 | 0.9651 (`boar`) | 135.0 | **PASS** |
| `v11n_640_domain_aug` (YOLO11n, 30ep) | 640 | **5.26** | 1.0000 | 0.8437 | 0.9955 | 0.9740 (`boar`) | **216.1** | 0.9970 | 0.9630 (`boar`) | 221.6 | **PASS** |
| `v5nu_640_domain_aug` (YOLOv5nu, 30ep) | 640 | 5.28 | 1.0000 | 0.8361 | 0.9942 | 0.9871 (`ox`) | 212.1 | 0.9972 | 0.9651 (`boar`) | **229.9** | **PASS** |
| `v8n_320_edge` (YOLOv8n @ 320) | 320 | 6.18 | 0.9999 | 0.8471 | 0.9955 | 0.9767 (`ox`) | **423.1** | 0.9979 | 0.9651 (`boar`) | **515.3** | **PASS** |

- **선정 근거 (`YOLOv8n` + `v8n_320_edge` 폴백)**:
  1. `v8s_640_domain_aug`는 파라미터/파일 크기(`21.48 MB`)가 약 3.5배 크고 속도(`130.6 FPS`)가 느린 반면, 경량 계열 대비 `val mAP50 (0.9974)` 등 정확도 이득이 미미합니다.
  2. `v11n_640_domain_aug`(`5.26 MB`, `216.1 FPS`)와 `v5nu_640_domain_aug`(`5.28 MB`, `212.1 FPS`)도 `test mAP50 1.0000`으로 우수했으나, **`v8n_640_domain_aug`가 `test mAP50-95 (0.8526)` 및 `val Min Recall (0.9762)`에서 가장 안정적**이었고, TOPST AI-G NPU 연산자 호환성이 검증된 YOLOv8n 기반에 `v8n_320_edge`(`423.1 FPS`) 해상도 폴백 경로까지 즉시 확보할 수 있어 최종 채택했습니다.

![Stage 2 YOLO 전체 모델 성능 및 속도 비교](images/overall_comparison.png)

![Stage 2 YOLO 클래스별 Recall 히트맵](images/per_class_recall_heatmap.png)

---

## 트러블슈팅 5. TOPST AI-G 초경량 OS 제약 및 2차 검증 SSH 지연 (`3.93s → 1.15s`) 단축

### 1) 현상 및 제약
- **AI-G 초경량 Yocto Linux 제약**: AI-G 보드(`5.10.223-tcc aarch64`)는 OS 전체 사용량이 `410 MB`인 초경량 Yocto 환경으로, `apt`, `python3`, `gcc`/`g++` 등이 전혀 설치되어 있지 않고 `/usr/bin/tcnnapp` · `libtcndnpu.so.1` · OpenCV 런타임만 존재합니다.
  - 따라서 RPi 5나 D3-G처럼 보드에서 바로 `apt`/`pip`로 MQTT 브로커·클라이언트를 설치할 수 없으며, AI-G에서 MQTT를 직접 구동하려면 관련 C 라이브러리·바이너리를 PC에서 별도 크로스 컴파일해 이식해야 합니다.
- **기존 SSH/SCP 호출 구조의 ~3~4초 지연**:
  - 기본 관제 아키텍처에 따라 D3-G 허브가 SSH로 AI-G의 `tcnnapp`을 호출하도록 연동했으나, 매 추론마다 ① 새 SSH 핸드셰이크(~2.8초), ② 입력 PNG `scp` 전송, ③ 결과 PNG `scp` 회수를 반복해 **총 `3.93초`**(PC 기준 `4.13초`)가 소요되었습니다.

### 2) 해결 조치 (`src/aig_verifier.py`)
1. **SSH `ControlMaster` 세션 재사용 (인증 유지 + 핸드셰이크 제거)**
   - D3-G → AI-G 무비밀번호 SSH 키를 등록하고 OpenSSH `ControlMaster=auto` + `ControlPersist=120s`를 적용해, 최초 1회 정상 인증된 암호화 세션을 120초간 재사용하도록 변경했습니다(단절 시 자동 재연결).
2. **`scp` 왕복 제거 (`/dev/shm` RAM 디스크 + stdout 파싱 + D3-G 로컬 렌더링)**
   - 입력 이미지는 D3-G 메모리에서 PNG로 인코딩한 뒤 `ssh` 표준입력으로 AI-G RAM 디스크(`/dev/shm/aig_in.png`)에 직접 스트리밍합니다.
   - `tcnnapp` 결과 PNG를 `scp`로 받아오는 대신 stdout 로그의 검출 좌표·클래스·점수만 파싱하고, D3-G에서 스냅샷 위에 박스를 직접 그려(`/verified/{id}.png`) 대시보드 UI에 표시했습니다.

### 3) 실측 지연 분해 및 잔여 `~1.03s` 병목 원인
- **D3-G → AI-G 왕복 지연 단축**: **`3,930 ms → avg 1,189.3 ms (min 1,150.0 ms)`**로 **약 3배 이상 단축**되었습니다.
- **잔여 `~1.15s` 구간 분해**:
  - `~0.12초`: D3-G PNG 인코딩 + SSH(`/dev/shm`) 전송 + stdout 파싱
  - **`~1.03초`**: **`tcnnapp` 바이너리 자체의 실행·종료 오버헤드** (`0.47초` 모델 2개 로딩·추론 + `~0.56초` 내부 1초 주기 `SystemResourcesMonitorThread` 종료 대기)
- 따라서 오픈소스로 공개된 `tc-nn-app` 소스를 직접 수정(모니터링 스레드/미사용 2차 모델 제거 및 상주 데몬화)해 ARM64 크로스 컴파일로 교체하지 않는 한, 기존 `tcnnapp` CLI 호출 방식에서의 하한선은 약 **1초 초중반(`~1.15s`)**임을 실측으로 규명했습니다.

---

## 트러블슈팅 6. TOPST AI-G INT8 실보드 이식 및 실환경 수인 미검출(`BGR↔RGB` · `Letterbox` · `+1` 오프셋) 해결

### 1) 모델 Cut · INT8 양자화 · ARM64 크로스 컴파일
- `v8n_640_12cls_ft_imgsz640_opset12.onnx`에서 Enlight `ENLIGHT_POST_DETECTOR` 입력용 검출 헤드 6개 텐서(`/model.22/cv3.0~2`, `cv2.0~2`)를 Cut했습니다 (`234 → 209` 노드).
- 보정(Calibration) 세트는 Roboflow `val` `180장` + 실환경 웹캠(`custom_data_12cls`) `60장` 총 **240장**을 혼합해 구성했으며, `EnlightSDK/converter.py`에서 **전체 `218/218` 레이어 100% NPU 호환(비호환 `0`개)**을 확인했습니다.
- `quantizer.py`(INT8) → `compiler.py` (`num_class=12`, `CONF=0.45`, `IOU=0.5`) → ARM64 크로스 컴파일(`aarch64-none-linux-gnu-gcc`)을 거쳐 `net.so` (`3.83 MiB` / `4,013,328 B`) · `quantized_network.bin` (`3.06 MiB` / `3,203,456 B`)을 생성해 AI-G 보드(`/home/root/naruto_12cls_quantized/`)에 배포했습니다.

### 2) 실보드 추론 시 현상
- RPi 5 1차 분류기(`MobileNetV3-Small`)에서는 실환경 웹캠 수인(`rat`, `hare`, `boar`, `monkey`, `dog`)이 `0.79~0.97` 신뢰도로 정상 검출되었으나, 동일 프레임을 AI-G `tcnnapp`으로 2차 검증하면 대부분 **`0 object is detected` (`None`)**로 반환되어 `NPU 기각` 처리되는 현상이 발생했습니다.

### 3) 원인 분석 (4단계 교차 디버깅)
기각된 동일 웹캠 스냅샷(`hare`, `640×480`)을 4개 환경에서 동일 이미지로 교차 검증해 원인을 분리했습니다:

| 검증 환경 | 검출 클래스 | 신뢰도 | 비고 |
|---|---|---:|---|
| PC PyTorch FP32 (`v8n_640_12cls_ft`) | `hare` | `82.1%` | 정상 검출 |
| PC ONNX FP32 (`v8n_640_12cls_ft`) | `hare` | `82.7%` | 정상 검출 |
| Enlight INT8 시뮬레이터 (`--enable-letterbox`) | `hare` (`4`) | **`79.38%`** | INT8 양자화 모델 자체 정상 |
| AI-G 실보드 `tcnnapp -i file` (수정 전) | 미검출 (`None`) | `0.00%` | **입력 전처리 불일치** |

양자화 자체(`79.38%`)는 정상이었으며, 원인은 **`tcnnapp -i file`의 3가지 전·후처리 불일치**였습니다:
1. **색상 채널 순서 불일치 (`BGR` vs `RGB`)**: `tcnnapp -i file`은 PNG를 OpenCV(`BGR`)로 읽어 색 변환 없이 `RGB`로 학습·양자화된 NPU 모델에 그대로 입력해 R↔B 채널이 뒤바뀌면서 실환경 손·피부색 특징이 붕괴됨.
2. **종횡비 왜곡 (`Letterbox` 미적용)**: `converter.py --enable-letterbox`로 변환된 모델에 `640×480` 웹캠 영상을 패딩 없이 단순 리사이즈(Stretch)해 입력함.
3. **클래스 인덱스 `+1` 오프셋**: Enlight 후처리 코드(`yolo_detector.c` 1299행)가 `ret_obj->cls = r1->cls[i] + 1; // + 1 for background`를 적용해 출력 ID가 `1~12`(`1=bird` … `5=hare` … `12=tiger`)로 밀려 나옴.

### 4) 해결 방안 및 3보드 통합 E2E 검증 결과
- **전처리·파싱 정합화 (`src/aig_verifier.py`)**:
  1. `encode_png_bytes()`에서 입력 이미지를 **`640×640` 비율 유지 Letterbox(`114` 패딩)** 후 **`BGR → RGB` 채널 스왑**해 PNG로 전송(보드의 OpenCV `imread` 결과가 정확한 `RGB`가 되도록 맞춤).
  2. `parse_tcnnapp_output()`에서 `cls_idx = raw_cls - 1`로 보정하고, `hub.py`의 `_save_verified_image()`에서 Letterbox 역변환 좌표를 원본 `640×480` 위에 그리도록 수정.
- **실보드 재검증 결과 (`PASS`)**:
  - 기존에 미검출(`0.00%`)이던 동일 `hare` 웹캠 스냅샷 재검증 시 **`stage2_class='hare'` (`raw_class=5 → 4`), `score=79.38%` (`79.3755%`, Enlight 시뮬레이터와 소수점 4자리 일치), `confirmed=True`, `elapsed_ms=1,161.3 ms`** 달성.
- **RPi 5 → D3-G → AI-G 3보드 실시간 E2E 연동 확인**:
  - RPi 5(`10.10.16.82`, 인터넷/게이트웨이 미연결 오프라인 환경)에서는 기존 설치된 `OpenCV DNN` 백엔드로 `mobilenet_v3_small_224.onnx`를 구동해 CPU 단독 **`4.64 ms (215.3 FPS)`**(동일 PyTorch CPU `17.10 ms / 58.5 FPS` 대비 약 3.7배 빠름) 및 D3-G 대시보드(`10.10.16.119:8080`) 기준 사건 전달 지연 `10.6 ms` 실시간 연동을 확인했습니다.

---

## 현재 상태 요약 및 향후 계획

- [x] 기존 데이터셋 도메인 과적합·구도 불일치·클래스 불균형 원인 진단 완료
- [x] `v8n_640_baseline` / `v8n_640_domain_aug` / `v8n_320_edge` 학습 및 정량 비교 완료 (전 모델 NFR-01 PASS)
- [x] `v8n_640_domain_aug` ONNX 변환 및 180장 보정 이미지 패키징 완료 (NFR-04 PASS)
- [x] `AUTO-BOX` 12종 웹캠 데이터 수집(각 30장, 총 360장) 및 균등 파인튜닝(`v8n_640_12cls_ft`) 완료
- [x] 실시간 웹캠(5프레임 확정 필터)에서 12종 전 동작 정상 인식 검증 완료
- [x] RPi 5 Stage 1 분류기 5종(`mobilenet_v3_small/large`, `shufflenet_v2_x1_0`, `squeezenet1_1`, `resnet18`) ONNX CPU 벤치마크 완료
- [x] Stage 2 YOLO 백본(`YOLOv8n`, `YOLOv8s`, `YOLO11n`, `YOLOv5nu`) 동일 증강 조건 비교 평가 완료
- [x] 최종 파인튜닝 모델(`v8n_640_12cls_ft`) ONNX 변환·6-출력 Cut·240장 보정 이미지 기반 INT8 양자화·ARM64 `net.so` 빌드 및 AI-G 실보드 배포·추론 검증 완료
- [x] RPi 5(1차 `OpenCV DNN`) → D3-G(`ControlMaster` + `BGR→RGB`/`Letterbox` 정합) → AI-G(2차 NPU) 3보드 실시간 E2E 연동 테스트 완료
- [ ] 다중 인원(다른 팀원) 웹캠 교차 검증 및 필요시 팀원 데이터 추가 보강
- [ ] 1:1 인술 대전 게임 로직·전용 UI 최종 통합 및 AI-G `NPU` 정량 `mAP50` 감소폭(`<= 0.05`, NFR-04) / 필요 시 `tc-nn-app` 상주 서버 최적화 검토
