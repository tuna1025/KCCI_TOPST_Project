# 나루토 인술 대결 — YOLOv8 손동작 학습·성능 비교·ONNX 내보내기 파이프라인

6조 프로젝트 문서(FR-01~07, NFR-01/02/04, WBS 1.2/2.2/6.1)에 맞춘 PC 학습, 성능 지표 비교, TOPST AI-G 전달용 ONNX/보정 이미지 패키징, 웹캠 1P/2P 디버거 코드입니다.

---

## 1. 기존 데이터셋 인식률 저하 원인 진단

현재 워크스페이스의 `Naruto.v1-naruto.yolov8` 데이터셋(총 6,142장: `train=4,300`, `valid=1,229`, `test=613`)을 점검한 결과, Roboflow 검증 수치에 비해 실제 웹캠 인식률이 낮아지는 핵심 원인은 다음과 같습니다.

1. **단일 인물·단일 배경 도메인 과적합 (Single-Source Overfitting)**  
   `train` 4,300장의 파일명 UUIDv1 MAC 주소가 모두 단일 장치(`c894027f4afb`)에서 촬영되었습니다(동일 인물, 흰색 반팔 티셔츠, 동일 실내 배경). 같은 촬영 세션을 무작위로 train/valid/test로 나눈 데이터셋이라 내부 `val` mAP는 높게 나오지만, 실제 다른 사람·다른 옷·다른 조명/배경의 웹캠에서는 성능이 급락합니다.
2. **단일 중앙 손 vs 1:1 양측 배치 불일치**  
   학습 데이터는 `multi=0`으로 화면 중앙에 손 하나만 크게 나온(바운딩 박스 면적 중앙값 ~13%) 640×640 Stretch 이미지입니다. 반면 실제 게임(FR-06)은 1P(좌측)와 2P(우측)가 양쪽에 서서 더 작고 치우친 위치에서 인을 맺습니다.
3. **클래스 불균형 (약 2.77배)**  
   `hare(218)`, `bird(235)`, `rat(249)`에 비해 `tiger(603)`, `snake(501)` 수가 많아 소수 클래스의 재현율(Recall)이 낮아지기 쉽습니다.

### 개선 방향
- **강한 도메인 일반화 증강 (`v8n_640_domain_aug`)**: 색조·채도·밝기 변화(`hsv_h/s/v`), 회전(`degrees=15`), 이동/스케일 변화(`translate=0.2, scale=0.6`), 원근/기울기, `mixup=0.15`, `erasing=0.2`를 적용해 배경과 조명 편향을 줄입니다.
- **팀 자체 테스트/보강 데이터 수집 (WBS 1.2 / 6.1)**: `src/webcam_test.py` 실행 중 `s` 키로 실제 시연 환경 이미지를 캡처해 라벨링 후 추가 학습·보정 데이터에 섞어 넣는 것을 권장합니다.

---

## 2. 실행 환경 (`pt` Conda 환경)

```powershell
conda activate pt
```
(또는 직접 실행: `C:\Users\kccistc\.conda\envs\pt\python.exe ...`)

---

## 3. 단계별 실행 명령어

### (1) 데이터셋 진단 & `data_resolved.yaml` 생성
```powershell
python src\check_dataset.py
```
- 출력: `configs\data_resolved.yaml`, `results\dataset_report\dataset_summary.json`, `dataset_summary.md`, `class_distribution.png`, `sample_grid.png`

### (2) 모델 학습 & 자동 성능 비교
실험 프리셋(`configs\experiments.yaml`):
- `v8n_640_baseline`: YOLOv8n @ 640 기본 증강 (50 epochs) — 비교 기준선
- `v8n_640_domain_aug`: YOLOv8n @ 640 강한 도메인 증강 + AdamW + Cosine LR (80 epochs, **추천**)
- `v8n_320_edge`: YOLOv8n @ 320 강한 도메인 증강 (80 epochs, AI-G FPS 부족 시 대안 M-01)
- `v8s_640_domain_aug`: YOLOv8s @ 640 강한 도메인 증강 (모델 크기 대비 성능 비교용)
- `v11n_640_domain_aug`: YOLO11n @ 640 강한 도메인 증강 (YOLO11 경량 백본 비교용)
- `v5nu_640_domain_aug`: YOLOv5nu @ 640 강한 도메인 증강 (YOLOv5 anchor-free 경량 백본 비교용)

```powershell
# 추천: 기본선 vs 도메인 증강 vs 320 엣지 3종 순차 학습 + val/test 자동 평가 + 비교표/차트 생성
python src\train.py --exp v8n_640_baseline v8n_640_domain_aug v8n_320_edge

# 4종 전체 비교 학습
python src\train.py --exp all

# 단일 프리셋만 빠르게 학습
python src\train.py --exp v8n_640_domain_aug
```

### (3) 개별 모델 평가 & 성능 비교표 재생성
```powershell
# 학습된 모든 best.pt를 val/test로 재평가
python src\evaluate.py --runs-dir runs\train --split both

# 특정 모델(.pt 또는 .onnx) 평가
python src\evaluate.py --weights runs\train\v8n_640_domain_aug\weights\best.pt --split test

# results\eval 아래 지표를 모아 비교 리포트/차트 생성
python src\compare_metrics.py
```
- 출력: `results\comparison\summary.csv`, `summary.md`, `overall_comparison.png`, `per_class_recall_heatmap.png`

### (4) ONNX 내보내기 & AI-G 보정 이미지 패키징 (FR-04 / NFR-04)
```powershell
python src\export_onnx.py --weights runs\train\v8n_640_domain_aug\weights\best.pt --calib-per-class 15 --verify-split val
```
- 출력 (`exports\<run_name>\`):
  - `*.onnx` (static batch=1, opset=12)
  - `calibration_images/`, `calibration_list.txt`, `classes.txt`
  - `export_report.json`, `handoff_manifest.md` (PT vs ONNX `mAP50` 감소폭 <= 0.05 자동 검증)

### (5) 실시간 웹캠 디버거 (단일 캠 기준, FR-05/07)
```powershell
python src\webcam_test.py --weights runs\train\v8n_640_domain_aug\weights\best.pt --conf 0.6 --confirm-frames 5
```
- 웹캠 1대당 플레이어 1명 기준(`--camera 0` / `--camera 1`로 캠 선택 가능)
- 단축키: `s` (원본+결과 이미지 `captures\`에 저장), `r` (확정 상태 초기화), `q` 또는 `ESC` (종료)

### (6) 실환경 웹캠 12종 균등 수집 & 파인튜닝 (WBS 6.1)
```powershell
# 1) AUTO-BOX(손 자동 타이트 추적)로 12종 전 동작 각 30장씩 수집
#    [b] 연속 저장 ON/OFF, [n/p] 동작 전환, [t] AUTO/MANUAL 박스 전환, [q] 종료
python src\collect_data.py --out-dir custom_data_12cls --target-per-class 30

# 2) 기존 데이터셋 + 수집 데이터를 12종 균등 병합해 파인튜닝 + val/test/custom_val 평가
#    (부분 클래스만 수집 시 잠식 방지 가드가 자동 동작함)
python src\finetune.py --custom-dir custom_data_12cls
```
- 파인튜닝 완료 후 `runs\train\v8n_640_12cls_ft\weights\best.pt`로 웹캠 테스트 및 `export_onnx.py`를 실행하면 됩니다.

### (7) RPi 5 Stage 1 경량 분류기 학습·웹캠 테스트·5종 벤치마크
```powershell
# 1) MobileNetV3-Small 단독 학습 + ONNX 변환 (13클래스: 12수인 + none)
python src\train_mobilenet.py --epochs 25

# 2) Stage 1 MobileNetV3-Small ONNX 단독 웹캠 테스트
python src\webcam_mobilenet.py --onnx exports\mobilenet\mobilenet_v3_small_224.onnx

# 3) RPi 5 CPU 후보 분류기 5종 일괄 벤치마크 (정확도 + ONNX CPU FPS + 모델 크기)
python src\benchmark_classifiers.py --epochs 15 --batch 64
```
- 벤치마크 출력: `results\benchmark_classifiers\summary.md`, `summary.csv`, `classifier_comparison.png`

---

## 4. 주요 학습 결과 요약 (상세 내역: [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md))

### Stage 1: RPi 5 CPU 1차 ROI 분류기 5종 비교 (`224×224`, ONNX CPU 4스레드)

| 모델 | ONNX (MB) | Val Acc | Test Acc | Custom Val Acc | Test Min Recall | ONNX CPU Latency | ONNX CPU FPS | 비고 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`mobilenet_v3_small`** | **5.85** | **100.00%** | 99.85% | **100.00%** | **100.00%** | **1.14 ms** | **878.4** | **RPi 5 최종 채택** |
| `mobilenet_v3_large` | 16.09 | 99.92% | 100.00% | 100.00% | 100.00% | 1.70 ms | 587.4 | 정확도 우수·연산량 증가 |
| `shufflenet_v2_x1_0` | 4.86 | 99.85% | 100.00% | 100.00% | 100.00% | 1.48 ms | 673.6 | 차선 경량 후보 |
| `squeezenet1_1` | 2.80 | 99.77% | 100.00% | 98.33% | 100.00% | 1.29 ms | 774.1 | `custom_val` 소폭 하락 |
| `resnet18` | 42.65 | 99.92% | 100.00% | 100.00% | 100.00% | 7.11 ms | 140.6 | 크기·지연시간 과다 |

![Stage 1 분류기 5종 비교](docs/images/classifier_comparison.png)

### Stage 2: TOPST AI-G NPU 2차 YOLO 객체 검출기 비교

| 모델 | Split | ImgSz | Weights (MB) | mAP50 | mAP50-95 | Min Class Recall | Total FPS | 비고 |
|---|---|---:|---:|---:|---:|---|---:|---|
| `v8n_640_baseline` | `val` / `test` | 640 | 6.21 | 0.9961 / 1.0000 | 0.9006 / 0.8975 | 0.9651 / 0.9915 | 215.5 / 192.7 | 실환경 웹캠 `horse` 편향 |
| **`v8n_640_domain_aug`** | `val` / `test` | 640 | 6.21 | **0.9993** / 1.0000 | **0.8526 / 0.8526** | **0.9762 / 0.9869** | 181.8 / 174.3 | **최종 백본 채택 (NFR-01 PASS)** |
| `v8s_640_domain_aug` | `val` / `test` | 640 | 21.48 | 0.9974 / 1.0000 | 0.8478 / 0.8493 | 0.9651 / 1.0000 | 135.0 / 130.6 | 크기·속도 대비 이득 미미 |
| `v11n_640_domain_aug` | `val` / `test` | 640 | 5.26 | 0.9970 / 1.0000 | 0.8402 / 0.8437 | 0.9630 / 0.9740 | 221.6 / 216.1 | 경량 최신 백본 비교군 |
| `v5nu_640_domain_aug` | `val` / `test` | 640 | 5.28 | 0.9972 / 1.0000 | 0.8323 / 0.8361 | 0.9651 / 0.9871 | 229.9 / 212.1 | YOLOv5 경량 백본 비교군 |
| `v8n_320_edge` | `val` / `test` | 320 | 6.18 | 0.9979 / 0.9999 | 0.8480 / 0.8471 | 0.9651 / 0.9767 | **515.3 / 423.1** | AI-G FPS 부족 시 경량 대안 |
| **`v8n_640_12cls_ft`** | **`custom_val` / `val` / `test`** | **640** | **6.21** | **1.0000 / 0.9995 / 1.0000** | **0.7773 / 0.8425 / 0.8438** | **0.6866 (`snake`) / 0.9510 / 1.0000** | **86.2 / 194.6 / 185.3** | **12종 웹캠 균등 파인튜닝 (실환경 정상 인식)** |

![Stage 2 YOLO 전체 비교](docs/images/overall_comparison.png)

![Stage 2 YOLO 클래스별 Recall 히트맵](docs/images/per_class_recall_heatmap.png)

## 5. 프로젝트 문서 합격 기준 (NFR)
- **NFR-01**: 검증 데이터 `mAP50 >= 0.85` **AND** 12종 모든 동작 `Recall >= 0.80`
- **NFR-02**: AI-G 양자화 모델 기준 `10 FPS` 이상 (부족 시 `v8n_320_edge` 사용)
- **NFR-04**: 변환·양자화 전후 `mAP50` 감소폭 `0.05` 이하
