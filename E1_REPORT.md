# RET-E1 | End-to-End Pipeline 및 외부 CME Catalog 검증

## 실험 범위와 코드 기준

RET의 patch ownership 차이가 공통 downstream을 통과한 뒤 catalog agreement, segmentation, leading-front kinematics에 남는지 비교했다. 대상은 2010-12-12, 2024-05-03, 2024-05-10 UTC다. 실험 시작 전에 D3를 `fdebb6719693cdcd7d5ebabe8d4c53ff3cfac46a`로 보존했고 `github/experiment/ret`의 원격 해시와 일치함을 확인했다. D3의 출발 보존점은 `d84c846957c53ceb7212e13c60c832f63616b43e`다. D3 R1/R2의 radial normalization과 D2-J의 수동 whole-CME grouping은 자동 평가에 적용하지 않았다.

| 구성 | tracking과 patch ownership |
|---|---|
| B0 | Main A5b PA-width-weighted CPA. 8-connected pre-tracking component size ≥8 patches, outward gate 4 px 허용, max missed frames 1, QC에서 종료 |
| B1 | D2-I I0. Fixed Gaussian과 normalized responsibility를 원본 4×4 Cartesian patch에 적용 |
| B2 | D2-I I1. Fitted H2 + normalized responsibility |
| B3 | D2-I I3. 동일 fitted H2 + absolute evidence allocation + residual-aware assignment |

B1–B3은 D2-I의 기존 D2 candidate ID, temporal association, owner mask 및 track history를 재사용했다. RET 입력은 D1-E2 best-static과 D1-F1 6시간 trailing window, τ=3시간의 R0다. I0는 patch 단위로 구현된 D2-I baseline이다. B2와 B3 간에는 H2 geometry와 candidate stream이 공통이다. B3에서는 절대 배분과 residual 경쟁을 함께 평가하므로 두 효과를 이 비교만으로 분리할 수 없다.

Main의 tracking, recovery, segmentation, catalog 코드는 시작 시 확인한 `c3de6e3`부터 사용자가 지정한 최신 로컬 main `a56e40cf1257cc1b9405b6afaa928c0196bd449f`까지 해당 경로의 수치 알고리즘 변경이 없었다. 외부 검증은 최신 체크아웃의 Stage 09 함수로 다시 계산했다. `cme_pipeline.__file__`의 실제 경로를 검사했고 subprocess import 순서는 protected main, RET 순서로 고정했다.

## 공통 입력과 downstream 계약

각 날짜의 네 tracker와 두 recovery 조건은 하나의 north-up RD manifest, RD DN/s, pair valid mask, target WCS, detection metadata, frame QC summary, P04 state, component labels를 공유했다. SHA-256과 파일 경로는 날짜별 `input_equivalence.json`에 기록했다. B1–B3의 pair ID와 UTC timestamp를 입력 frame cache와 대조했고, detected patch 밖의 owner와 predicted-only owner를 거부했다. 각 owner grid에는 patch당 최대 하나의 track ID가 존재한다. Main의 A5b 전처리 component size filter는 B0의 tracking 계약에 포함된다.

2024년 두 날짜는 기존 native D4 detection을 재사용했다. 2010년은 같은 historical C0 detection 위에서 A5b와 RET를 비교했다. 따라서 2010년 B0의 해석은 해당 detector를 조건으로 한 비교다. 새 2010 D4 결과나 hardware 독립적인 standalone 실행과 동일시할 수 없다. Target-day 지표는 evaluation rows에서 합산했다. WARMUP과 QC 제외 상태는 원본 manifest와 시각화에 남겼다.

RET adapter는 original detection component labels와 별개로 owner ID를 전달했다. Observed state의 실제 owner footprint에서 원형 최소 포함 PA interval과 최대 patch-center radius를 계산했다. CPA는 기존 D2 CPA, RET dominant mode는 `ret_velocity_mode_kms`에 별도로 보존했다. Observed 후보에 owner가 없으면 observed front/PA support는 결측이다. Main adapter는 첫 observed mask를 birth radius의 입력으로 사용하므로 그 frame의 ownership이 비어 있으면 나중에 mask가 생겨도 birth gate 통과를 보장하지 않는다. 이 조건은 결과의 일부다.

| 공통 단계 | 설정 및 코드 |
|---|---|
| Family association | `IdentityAssociationStage`, track 1개당 family 1개 |
| Birth / size / persistence | 최대 birth radius 30 px, 관측된 detected patch ≥10, size-qualified 관측 3회 연속 |
| Recovery OFF | 통과 family의 원본 owner mask를 그대로 segmentation 입력에 전달 |
| Recovery ON | Main `ApplyRecoveryAfterGatesStage` signed dynamic PA. Occulter 16.326 px, radial half-window 13.35 px, PA margin 5°, Gaussian σ=1. Signed smoothed RD와 T24를 기존 방식으로 적용 |
| Segmentation | Main `IslandFirstSegmentationStage`, min island 16 px, max hole fill 16 px, radial range 22–122.5 px |
| Catalog | Main `build_cme_catalog`, family별 segmentation과 actual UTC로 height–time fit 및 speed quality 계산 |

Recovery는 gate 이후만 작동한다. Gate에서 탈락한 track과 별개의 family를 복원하거나 다시 묶지 않는다. Recovery의 기존 내부 extrapolation에는 pair index 차이 × 0.5 h 근사가 남아 있다. Catalog speed의 timestamp 처리와 구별해야 한다. 여러 family 영역이 겹칠 수 있으므로 표의 총 segmentation 픽셀은 family별 frame 합계다. 이 값은 전체 union area 또는 검증된 CME 물리 면적과 다르다.

## 외부 검증

최신 main Stage 09의 `standard_external_validation_parent.evaluate`, `standard_global_validation.evaluate_global`, `standard_time_pa_validation.evaluate_time_pa`, `standard_profile_validation.evaluate_profiles`를 이용했다. Standalone E1 payload를 이 함수의 입력 형식으로 연결했다. Main run-tree 교체나 외부 정보를 사용한 upstream 재실행은 없었다.

| 참조 | 가용 범위 및 현재 지표 |
|---|---|
| SEEDS | 세 날짜. Target usable RD의 900초 이내인 reference frame을 evaluator에 전달. 기존 Hungarian one-to-one, mean angular IoU ≥0.1, 겹치는 frame ≥1 |
| CACTus | 세 날짜. Liftoff interval과 겹친 prediction의 union angular sector IoU가 양수인 edge로 기존 matching 적용. Reference denominator는 해당 구간에 실제 target usable RD가 있는 이벤트 |
| MVCC | 2010-12-12 CORSET 모양 자료. 60초 alignment, mean angular IoU ≥0.1, 2024 두 날짜는 coverage 밖 |
| Göttingen | 최신 main의 normalized selected-event list. 2010년 보조 onset/PA 비교에 사용. 120분, 30° 기본 설정과 strict/multi-PA sensitivity. 주요 F1 denominator에 포함하지 않음 |

Global 검증은 최신 main의 기본 `report-union`, 60초, 2.7–15 R☉, center-relative height를 사용했다. 양쪽 모두 empty인 anchor는 제외, 한쪽만 empty이면 0이다. CACTus의 global angular 지표는 liftoff proxy다. MVCC profile은 1/2/4/8° bin, 최대 10° gap, 0.5 R☉ band를 사용했고 MVCC HT의 R☉/degree 해석은 명시적 가정이다. 각 reference snapshot과 SHA-256은 `external/<DATE>/`에 있다. Global sector와 profile은 proxy geometry agreement이며 pixel-level CME ground truth가 없다.

Catalog-relative precision의 unmatched prediction은 confirmed false positive가 아니다. Many-to-many edge 개수는 fragmentation/merging의 가능성을 나타낸다. Catalog의 onset 또는 first observed time 정의가 다르므로 CACTus liftoff를 직접 onset error로 쓰지 않았다. Published speed와 E1 segmented-front slope는 정의를 검증할 수 없어 같은 오차 계산에 사용하지 않았다. 보조 kinematics는 관측 front를 시간 정렬하고 양쪽에 서로 다른 시각의 유효 height가 3개 이상 있을 때 각각 OLS slope를 계산했다. Reference timestamp 중복은 더 가까운 E1 frame만 남겼으며 파장이나 band가 같은 front point를 보았다는 보장은 없다.

## 결과 요약

24개 pipeline 조합이 catalog 생성까지 완료됐다. RET 전체가 main A5b를 일관되게 앞선 근거는 없다. H2는 2024-05-03의 angular agreement를 크게 개선했지만, 2024-05-10의 B0 우위를 뒤집지 못했다. 대표 확대 후보는 **B2, recovery OFF**이며 B0 OFF/ON을 계속 대조해야 한다. B3는 narrow-mask sensitivity로 남길 가치가 있다.

| UTC date | 방법 | Detected / owned | Track → birth → admitted | Recovery 추가 patch | Pixel OFF → ON | Catalog OFF / ON |
| --- | --- | --- | --- | --- | --- | --- |
| 20101212 | B0 | 4,697 / 3,584 | 15 → 15 → 5 | 1,739 | 24,847 → 54,073 | 5 / 5 |
| 20101212 | B1 | 4,697 / 3,410 | 17 → 9 → 7 | 1,876 | 22,265 → 67,254 | 7 / 7 |
| 20101212 | B2 | 4,697 / 2,773 | 17 → 6 → 5 | 1,285 | 12,982 → 40,380 | 5 / 5 |
| 20101212 | B3 | 4,697 / 1,814 | 17 → 5 → 4 | 1,102 | 10,064 → 33,804 | 4 / 4 |
| 20240503 | B0 | 10,209 / 8,683 | 31 → 31 → 12 | 25,639 | 65,429 → 429,167 | 12 / 12 |
| 20240503 | B1 | 10,209 / 3,649 | 14 → 6 → 6 | 10,489 | 30,806 → 169,884 | 6 / 6 |
| 20240503 | B2 | 10,209 / 2,363 | 14 → 7 → 7 | 3,897 | 21,557 → 79,175 | 7 / 7 |
| 20240503 | B3 | 10,209 / 1,257 | 14 → 7 → 7 | 2,007 | 12,076 → 45,137 | 7 / 7 |
| 20240510 | B0 | 7,960 / 7,259 | 24 → 24 → 10 | 5,994 | 60,091 → 140,348 | 10 / 10 |
| 20240510 | B1 | 7,960 / 6,954 | 22 → 10 → 8 | 7,053 | 42,472 → 171,303 | 8 / 8 |
| 20240510 | B2 | 7,960 / 6,058 | 22 → 9 → 7 | 5,517 | 36,213 → 143,187 | 7 / 7 |
| 20240510 | B3 | 7,960 / 3,960 | 22 → 9 → 7 | 4,400 | 24,366 → 104,400 | 7 / 7 |

VALID target anchors는 31/43/31개였다. 2010년 target 내 초기 WARMUP 2개, 2024-05-10에는 GLOBAL_ACTIVATION 10개와 SPATIAL_QC 2개가 있었다. 2024년 B0 owner arrays는 해당 native A5b archive와 bit-exact였다.

### Catalog-relative event F1

각 셀은 recovery OFF / ON이다. 낮은 F1의 원인은 event count뿐 아니라 각 catalog의 시간·각도 정의 및 reference 가용성이 포함된다.

| UTC date | 참조 | B0 | B1 | B2 | B3 |
| --- | --- | --- | --- | --- | --- |
| 20101212 | CACTus | 0.308 / 0.308 | 0.667 / 0.800 | 0.462 / 0.462 | 0.500 / 0.500 |
| 20101212 | MVCC | 0.667 / 0.667 | 0.333 / 0.333 | 0.400 / 0.400 | 0.400 / 0.400 |
| 20101212 | SEEDS | 0.667 / 0.667 | 0.769 / 0.615 | 0.545 / 0.545 | 0.400 / 0.400 |
| 20240503 | CACTus | 0.364 / 0.364 | 0.750 / 0.750 | 0.750 / 0.750 | 0.750 / 0.750 |
| 20240503 | SEEDS | 0.462 / 0.462 | 0.545 / 0.545 | 0.727 / 0.727 | 0.727 / 0.727 |
| 20240510 | CACTus | 0.750 / 0.750 | 0.500 / 0.500 | 0.545 / 0.545 | 0.545 / 0.545 |
| 20240510 | SEEDS | 0.667 / 0.667 | 0.500 / 0.500 | 0.667 / 0.533 | 0.533 / 0.533 |

| 참조 | 방법 | OFF matches/reference/predictions | ON matches/reference/predictions | F1 OFF / ON |
| --- | --- | --- | --- | --- |
| CACTus | B0 | 7/16/16 | 7/16/16 | 0.438 / 0.438 |
| CACTus | B1 | 11/16/19 | 12/16/19 | 0.629 / 0.686 |
| CACTus | B2 | 9/16/16 | 9/16/16 | 0.562 / 0.562 |
| CACTus | B3 | 9/16/15 | 9/16/15 | 0.581 / 0.581 |
| MVCC | B0 | 1/1/2 | 1/1/2 | 0.667 / 0.667 |
| MVCC | B1 | 1/1/5 | 1/1/5 | 0.333 / 0.333 |
| MVCC | B2 | 1/1/4 | 1/1/4 | 0.400 / 0.400 |
| MVCC | B3 | 1/1/4 | 1/1/4 | 0.400 / 0.400 |
| SEEDS | B0 | 10/21/13 | 10/21/13 | 0.588 / 0.588 |
| SEEDS | B1 | 12/21/19 | 11/21/19 | 0.600 / 0.550 |
| SEEDS | B2 | 12/21/16 | 11/21/16 | 0.649 / 0.595 |
| SEEDS | B3 | 10/21/15 | 10/21/15 | 0.556 / 0.556 |

### 최신 Stage 09 global angular IoU

각 catalog의 평가 가능한 frame을 분모로 한 mean angular IoU다. Event F1과 다른 지표다.

| UTC date | 참조 | B0 | B1 | B2 | B3 |
| --- | --- | --- | --- | --- | --- |
| 20101212 | CACTus | 0.178 / 0.220 | 0.205 / 0.261 | 0.210 / 0.282 | 0.162 / 0.262 |
| 20101212 | MVCC | 0.134 / 0.154 | 0.139 / 0.168 | 0.175 / 0.213 | 0.198 / 0.264 |
| 20101212 | SEEDS | 0.351 / 0.354 | 0.266 / 0.279 | 0.260 / 0.294 | 0.222 / 0.294 |
| 20240503 | CACTus | 0.184 / 0.143 | 0.184 / 0.163 | 0.425 / 0.303 | 0.429 / 0.430 |
| 20240503 | SEEDS | 0.161 / 0.121 | 0.132 / 0.123 | 0.290 / 0.227 | 0.315 / 0.316 |
| 20240510 | CACTus | 0.409 / 0.456 | 0.393 / 0.409 | 0.283 / 0.338 | 0.217 / 0.257 |
| 20240510 | SEEDS | 0.334 / 0.361 | 0.289 / 0.278 | 0.238 / 0.272 | 0.218 / 0.251 |

SEEDS 기준 B2는 B1보다 matched CPA/width 오차가 작아졌다. Recovery OFF에서 median absolute CPA error는 42.6° → 12.1°, median signed width error는 +95.7° → +13.4°였다. ON은 +102.5° → +46.5°였다. B3 OFF의 −27.4°는 shrinkage가 지나칠 수 있음을 보여 준다. B3가 ON에서 더 작은 CPA 오차를 보이더라도 비교 21개 중 match가 10개로 줄어 선택된 subset이 달라진다. B2의 pooled SEEDS F1은 OFF 0.649 / ON 0.595, B3는 양 조건 0.556이다. CACTus에서 B1의 F1이 가장 높았지만 matched angular IoU는 ON에서 B1 0.384, B2 0.591이었고 edge 단위 fragment/merge도 더 많았다.

SEEDS에 대해 multiple eligible predictions를 가진 reference count는 OFF/ON 기준 B0 3/4, B1 5/7, B2 4/6, B3 3/5였다. 반대 방향의 multiple reference edges는 7/7, 3/4, 4/4, 2/3이었다. MVCC는 단 한 개의 evaluable reference에서 모든 방법이 한 번 매칭됐고 RET 각 조건에 multiple eligible predictions가 있었다. Identity association은 T7/T8을 같은 family로 합치지 않았다. 전체 edges와 matched event별 onset, duration, circular CPA, width는 `potential_many_to_many_matches.csv`, `geometry_errors.csv`, `aligned_front_kinematics.csv`에 있다.

### Leading front와 speed

| 참조 | 방법 | Aligned slope n OFF / ON | Median |Δv| OFF / ON km/s | Median per-event height MAE OFF / ON R☉ |
| --- | --- | --- | --- | --- |
| MVCC | B0 | 1 / 1 | 222.3 / 249.1 | 3.03 / 2.78 |
| MVCC | B1 | 1 / 1 | 154.5 / 208.8 | 3.22 / 2.15 |
| MVCC | B2 | 1 / 1 | 176.1 / 213.0 | 3.26 / 2.17 |
| MVCC | B3 | 1 / 1 | 65.6 / 160.8 | 0.52 / 1.45 |
| SEEDS | B0 | 6 / 7 | 158.6 / 99.1 | 1.56 / 2.40 |
| SEEDS | B1 | 8 / 9 | 225.6 / 245.6 | 3.09 / 3.30 |
| SEEDS | B2 | 10 / 9 | 263.8 / 698.9 | 1.23 / 2.20 |
| SEEDS | B3 | 8 / 8 | 168.9 / 219.6 | 1.07 / 1.77 |

Catalog speed quality는 EXPLORATORY, LOW_CONFIDENCE 또는 INSUFFICIENT_FRAMES였다. SEEDS와 같은 기간을 대조한 B2 ON의 median 속도 오차가 699 km/s였다. 원본 fitted speed는 과학적 해석 전에 front continuity와 QC 확인이 필요하다. CACTus의 published speed는 angular-sector velocity이며 이 slope 오차 표에서 제외했다. MVCC profile 결과는 2010년 구성별 `validation/main_stage09/global_profile_scores.csv`에서 PA support, shared support, radial MAE, bias, region/band IoU로 확인할 수 있다.

## Recovery가 outer front와 mask에 미친 영향

Recovery ON에서 12개 날짜×tracking 비교 모두 총 family-pixel 면적이 증가했고 catalog event 수는 그대로였다. 2024-05-03 B0는 65,429 → 429,167 family pixels(6.56배), B1은 30,806 → 169,884(5.51배)였다. 같은 날 B0에서 global SEEDS angular IoU는 0.161 → 0.121, CACTus는 0.184 → 0.143으로 하락했고 event F1은 그대로였다. 작은 면적만으로 품질을 판정할 수는 없지만 이 경우 면적 증가가 외부 angular agreement를 개선하지 못했다. B2는 2024-05-03 median event width가 132.7 → 157.1°로 증가했고 SEEDS global angular IoU가 0.290 → 0.227로 감소했다. 2024-05-10 B0에는 같은 방향의 악화가 없었다. 그날 B0 ON은 CACTus global IoU 0.456, SEEDS 0.361로 두 지표 모두 OFF보다 높았다.

2010 Pair 33–44의 B1 T7/T8 원본 outer patch 관측 합계 377개 중 B2가 같은 RET tracks에 342개, B3가 298개를 배정했다. T9 trailing patch 합계 270개 중 B2 242개, B3 183개였다. B0의 어느 track이든 소유한 경우는 각각 357개와 247개로, identity 비교에는 사용할 수 없다. Recovery ON union이 OFF union에 추가한 B1 reference patches는 outer에서 B0/B1/B2/B3 각각 5/0/6/9개, trailing에서 2/0/0/16개였다. 이 교집합은 어떤 family가 회수했는지 보장하지 않으며 reference footprint 자체가 ground truth가 아니다. 넓은 recovery 면적과 실제 reference outer patch 회수가 별개라는 점은 분명하다.

### 대표 관측

- **2010-12-12, Pair 34/36 → 42.** B1/B2/B3 모두 T7/T8과 T9를 별개 catalog family로 내보냈다. B2 ON의 T7/T8 segmented-front fit은 약 15/0 km/s이고 두 fit 모두 LOW_CONFIDENCE였다. B1 ON의 같은 ID는 664/432 km/s, B3 ON은 467/533 km/s로 모두 EXPLORATORY였다. B2가 유지한 더 긴 T7/T8 catalog 수명이 곧 안정적인 outer-front 측정을 뜻하지 않는다. T9의 B1/B2 ON slope는 각각 −15/−20 km/s였고 LOW_CONFIDENCE였다. Negative fitted slope는 CME 역전파의 증거로 해석하지 않았다.
- **2024-05-03, Pair 103.** PA 110° streamer와 broad CME가 함께 있는 비교 화면이다. B0/B1/B2/B3 ownership은 159/176/157/83개, ON union은 307/335/310/150개였다. 가장 보수적인 B3도 이 frame에서 67개를 추가했다. B2/B3는 그날 SEEDS F1 0.727, B0는 0.462였다. Reference angular intervals는 stationary streamer의 object-level labels를 제공하지 않아 false absorption을 수치로 확정할 수 없다.
- **2024-05-10, Pairs 132/134.** Slow NE와 단일 candidate의 distant assignment를 확인한 기존 D2-I control이다. Pair 134 ownership은 B1/B2/B3 152/87/61개, ON union은 273/98/71개였다. H2와 residual competition을 적용하면 총 mask가 줄었지만 그날 SEEDS 및 CACTus의 global agreement는 B0가 가장 높았다. Patch count 감소를 distant false ownership만 제거한 결과로 해석할 수 없다. Pair 132에서는 B2 gate OFF 입력이 78개, B3가 51개였다. 같은 날짜의 12개 QC 제외 frame은 평가와 overlay scoring에서 분리했다.

## 실행 시간과 메모리

날짜별 `runtime.json`과 합계 `runtime_summary.csv`는 tracking/adapter, gates, recovery, segmentation, catalog 각 stage의 wall/CPU를 기록한다. 재사용 upstream 로드 시간을 별도로 기록했다. OFF incremental wall 0.97–4.38 s, ON 10.25–51.20 s, 최신 Stage 09 global/time/profile 단계는 조합당 약 0.10–0.83 s였다. E1 daily process peak RSS 304–554 MiB다. 여러 조합을 한 process에서 실행했으므로 peak RSS는 각 개별 조합의 단독 사용량을 뜻하지 않는다. Catalog별 matching 시간은 `external_catalog_metrics.csv`에 별도 기록했다. 저장 용량은 `runtime_summary.csv`의 `result_bytes`와 아래 `du`로 확인할 수 있다.

| 날짜 | 기존 D2-I 전체 wall / peak RSS | 공통 D1-F1+localization/association | 공통 H2 fit | ownership I0 / I1 / I3 |
| --- | --- | --- | --- | --- |
| 20101212 | 100.24 s / 522 MiB | 93.85 s | 1.95 s | 0.62 / 0.44 / 0.42 s |
| 20240503 | 319.81 s / 725 MiB | 311.81 s | 1.27 s | 0.65 / 0.66 / 0.60 s |
| 20240510 | 319.62 s / 718 MiB | 309.75 s | 2.02 s | 0.96 / 0.74 / 0.75 s |

D2-I의 `upstream_sec`는 evidence와 localization/association을 묶은 계측이다. 이 시간에서 RET evidence와 D2 tracking만을 별도로 추정하지 않았다. RET와 main 각각의 independent raw-input end-to-end wall/CPU/RSS, fresh RD/QC/detection 처리 시간은 E1에서 측정하지 않았다. 위 숫자를 더해 standalone benchmark로 제시할 수 없다. 원본 D2-I 로그의 처리량은 동일 코드의 caching 효과를 이해하는 데 사용했다.

## Regression과 검증

- 구현 전 RET regression 107 passed, 1 failed. 구현 후 더 넓은 RET 파일 집합과 새 adapter test에서 116 passed, 1 failed. 두 실행의 실패는 `tests/test_ret_patch_association.py::TestRETPatchAssociation::test_downstream_adapter_and_gate_contracts`이며 `runs` symlink 경유로 protected main의 `pipeline.log`에 쓰려다 발생한 기존 read-only 실패다. Main이나 테스트 허용 오차를 변경하지 않았다.
- 최신 main Stage 09 관련 선택 테스트 12 passed. 날짜별 8개 end-to-end run, original detector support, observed-only ownership, archive ownership exactness, OFF⊆ON recovery union, one-to-one matching 및 catalog denominator를 자동 검사했다.
- 공통 upstream manifest의 파일 해시 24개가 모두 다시 일치했고 2024년 두 B0 ownership archives도 정확히 일치했다. E1은 새 출력 경로에 저장했다. 2024-05-10의 중단된 첫 시도 `matrix01/20240510`은 이력으로 두었고 결과에는 `matrix02`만 사용했다.

## 결론과 다음 실험

1. **RET의 이점은 날짜와 catalog에 의존한다.** B2/B3는 2024-05-03에서 강했고 B1은 CACTus event F1이 가장 높았다. 2024-05-10에서는 B0의 angular agreement가 더 높았다. 2010 MVCC event F1은 B0 0.667과 RET 0.333–0.400이었지만 global MVCC angular IoU의 순위는 다르다.
2. **H2가 개선한 지표는 matched angular geometry다.** B2는 fixed geometry B1에 비해 대표 CPA·width 오차를 줄였다. Width가 줄더라도 front가 시간에 따라 같은 물리 구조를 따르는지는 별도 검증이 필요하다.
3. **Catalog-level 균형에는 B2 OFF가 가장 적합한 RET 확대 후보였다.** B3는 weak 또는 trailing support를 잃었고, 작은 CPA 오차와 좋은 global IoU가 나온 날짜에도 더 많은 참조 event를 놓칠 수 있었다.
4. **Fragmentation은 gate를 통과한 뒤에도 남았다.** T7/T8/T9가 각각 event로 나왔고 ON recovery는 이를 해결할 수 없다. Catalog마다 여러 predicted candidates가 같은 reference에 연결됐다.
5. **Recovery는 일부 실제 footprint를 되찾지만 outer-front 손실을 메우기에는 부족했다.** 특히 넓어진 mask가 항상 angular agreement 개선으로 이어지지 않았다. 2024-05-03은 과도한 width/area 증가의 대표 사례다.
6. **Kinematics는 탐색용이다.** Patch ownership, leading-pixel 선택, fit window 및 track persistence가 speed를 크게 바꾼다. RET dominant velocity를 segmented leading-front speed와 같은 단위라는 이유로 교환할 수 없다.
7. **다음 집중 연구는 2010 T7/T8과 2024-05-10 NE를 포함한 짧은 사례에서, 관측 outer-front support의 시간적 연결과 gate 이전의 누락을 직접 진단하는 것이다.** B2 OFF와 B0를 기준으로 candidate extraction, ownership, temporal association 중 어느 단계에서 처음 단절되는지 분해할 수 있다. 이 단계에서 merge 정책이나 recovery margin을 retune할 근거는 부족하다.

세 날과 제한된 가용 catalog만으로 모집단 일반화나 통계적 우위를 주장하기 어렵다. Main 공식 Stage 09의 daily metrics를 사용했다. 기간 비교의 pooled event count는 날짜별 match의 descriptive sum이며 cross-day event re-identification은 수행하지 않았다.

## 재현 명령과 결과 위치

Python은 `/home/aababc/stereo_cor2_clean/.venv/bin/python`을 사용했다. 아래는 새로운 고유 실행 ID `repro02`의 예다. 기존 run ID는 2010년 `pilot01`, 2024-05-03 `matrix01`, 2024-05-10 `matrix02`다.

```bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH=/home/aababc/stereo_cor2_clean:/home/aababc/stereo_cor2_ret
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/e1-mpl
p=/home/aababc/stereo_cor2_clean/.venv/bin/python
src=experiments/ret_tracking
rev=$(git -C /home/aababc/stereo_cor2_clean rev-parse HEAD)
test "$rev" = a56e40cf1257cc1b9405b6afaa928c0196bd449f || exit 1
for day in 20101212 20240503 20240510; do
  "$p" "$src/run_e1_pipeline_catalog_validation.py" "$day" --attempt repro02 || exit
  "$p" "$src/evaluate_e1_main_stage09.py" "$day" --attempt repro02 --main-revision "$rev" || exit
  "$p" "$src/render_e1_pipeline_catalog_validation.py" "$day" --attempt repro02 --export-id repro02 || exit
  "$p" "$src/plot_e1_event_diagnostics.py" "$day" --attempt repro02 --export-id repro02 || exit
done
"$p" "$src/summarize_e1_pipeline_catalog_validation.py" --summary-id repro02 20101212:repro02 20240503:repro02 20240510:repro02
"$p" "$src/summarize_e1_stage_changes.py" --summary-id repro02 20101212:repro02 20240503:repro02 20240510:repro02
"$p" "$src/verify_e1_pipeline_catalog_validation.py" 20101212:repro02 20240503:repro02 20240510:repro02
"$p" "$src/render_e1_reference_cases.py" 20101212 --attempt repro02 --export-id repro02 34 36 42
"$p" "$src/render_e1_reference_cases.py" 20240503 --attempt repro02 --export-id repro02 103
"$p" "$src/render_e1_reference_cases.py" 20240510 --attempt repro02 --export-id repro02 132 134
env -u PYTHONPATH "$p" -m pytest -q -p no:cacheprovider \
  tests/test_d1*.py tests/test_d2*.py tests/test_ret*.py tests/test_signed_ret*.py tests/test_e1_downstream_adapter.py
```

결과 루트는 `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_e1_pipeline_catalog_validation/`이다. 세 날짜 집계는 `tables/matrix_v01/`, 외부 source provenance는 `external/<DATE>/`, stage logs는 `logs/`에 있다. 날짜별 성공한 run에는 `B0..B3/{OFF,ON}`별 recovery mask, family segmentation, event/frame catalog, Stage 09 검증 CSV와 JSON이 있다. `tracking_gate_diagnostics.csv`에는 unassigned, rejected, observed/predicted count가 있다. `recovery_event_deltas.csv`와 `recovery_catalog_deltas.csv`에는 paired ON−OFF pixel/width/front/speed와 catalog agreement 변화가 있다.

### WSL에서 시각화 열기

각 날짜의 `visualizations/v01/<DATE>/`에는 아래 다섯 가지 GIF와 동명의 PNG ZIP이 있다. 개별 PNG는 같은 이름의 하위 디렉터리에 있고, `<종류>_contact_01.png`부터 chronological contact sheet를 저장했다. Full-day catalog 애니메이션은 SEEDS angular overlay와 ON prediction을 보여 준다. 대표 static은 MVCC front 및 CACTus liftoff proxy와 predicted speed quality도 보여 준다.

```bash
e=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_e1_pipeline_catalog_validation
v="$e/visualizations/v01"
for day in 20101212 20240503 20240510; do
  for kind in tracking recovery segmentation_OFF segmentation_ON catalog; do
    wslview "$v/$day/$kind.gif"
  done
  wslview "$v/$day/event_diagnostics/event_diagnostics.png"
done

wslview "$v/20101212/reference_cases/pair_0034.png"
wslview "$v/20101212/reference_cases/pair_0036.png"
wslview "$v/20101212/reference_cases/pair_0042.png"
wslview "$v/20240503/reference_cases/pair_0103.png"
wslview "$v/20240510/reference_cases/pair_0132.png"
wslview "$v/20240510/reference_cases/pair_0134.png"

explorer.exe "$(wslpath -w "$v")"
explorer.exe "$(wslpath -w "$e/tables/matrix_v01")"
du -sh "$e"
```
