# Antigravity 인계 | RET-D40-A Gaussian spatial coverage audit

## 검토 요청

2010-12-12 Pairs 038–040에서 signed RD에 보이는 상단 좌측 구조가 T6의 Gaussian-owned Q보다 넓어 보이는 이유를 독립적으로 검토해 주세요. 원래 Gaussian fit이나 tracker를 바꾸기 전에, **어느 단계에서 어느 위치의 evidence가 달라졌는지** 아래 배열과 그림으로 대조하는 것이 이번 검토의 목적입니다.

## 작업 환경과 보존 상태

- WSL worktree는 `/home/aababc/stereo_cor2_ret`, branch는 `experiment/ret`입니다.
- 로컬 D40 보존 tag는 `ret-d40-verified`, commit은 `ce31e3190fe7042b93021af6a25f190f76a2e90b`입니다. D40-A 소스와 보고서는 이 checkpoint 위의 미커밋 변경입니다.
- Protected main `/home/aababc/stereo_cor2_clean`은 읽기 전용으로 취급합니다. Python은 해당 경로의 `.venv/bin/python`을 사용합니다.
- D40-A는 original G0 joint F3, B2 positive RET, O2 ownership, C2/B0 membership을 그대로 사용했습니다. 재검토 중 기존 결과 덮어쓰기, 재피팅, segmentation 변경, commit 및 push는 보류해 주세요.
- 세 날짜 339개 관측의 RET·Q·parameters·weights·membership parity, contour causal check 50건, regression 205개, artifact SHA-256 907개를 확인했습니다.

## 핵심 결과

스크린샷의 붉은 polygon은 실행 환경에서 확인되지 않았습니다. 아래 값은 fallback **PA 20°–80°, 반경 22.0–122.5 native px**의 retrospective ROI에 한정됩니다. ROI는 물리적 CME 정답 mask가 아닙니다. 세 Pair의 실제 B0 membership은 모두 **T6, Gaussian slot 1**입니다.

| Pair | ROI RET 중 T6 할당 | 다른 미확정 Gaussian 할당 | Background / unexplained | Absolute RD 중 negative | 현재 opacity ≤ .10 위치의 T6 Cartesian Q mass |
|---|---:|---:|---:|---:|---:|
| 038 | 45.9% | 33.6% | 7.0% / 13.5% | 31.5% | 3.34% |
| 039 | 57.4% | 26.1% | 3.8% / 12.6% | 41.4% | 2.96% |
| 040 | 74.5% | 16.2% | 2.4% / 6.8% | 57.3% | 5.15% |

- **038.** Positive RD의 ROI radial peak는 29.03 px, 실제 전처리 peak는 30.04 px, final RET peak는 45.12 px입니다. PA 52°, r=32.05 px의 대표 밝은 위치는 winning trajectory에서 현재 관측만 유효했고 outward와 matched static이 각각 11.045여서 final RET가 0이었습니다. 남은 ROI RET의 33.6%는 다른 pending Gaussian에 배분됐습니다.
- **039.** 전처리와 final RET의 ROI peak는 모두 37.08 px입니다. PA 51°, r=54.16 px의 별도 밝은 위치에서는 current-only trajectory의 outward와 matched static이 각각 4.683으로 상쇄됐습니다. 남은 lateral evidence에는 Gaussian 간 배분 차이도 있었습니다.
- **040.** T6의 FWHM은 16.06°→24.09°→32.83°로 넓어졌고 T6의 ROI RET 비중도 증가했습니다. 동시에 negative RD가 absolute RD의 과반이었습니다. PA 22°, r=82.30 px의 억제 cell에서는 유효 samples가 8개였으나 static .333이 outward .296보다 컸습니다. 038·039의 대표 current-only 사례와 원인이 다릅니다.
- **전후 구간.** Pairs 042–043에는 ROI RET가 남아 있었지만 T6의 current association이 없었습니다. Pair 044에서 나타난 T7은 새 ID입니다. 이전 contour가 감쇠해 남아 있는 것과 현재 Gaussian association을 구분해야 합니다.

현재 RD와 preprocessed input 및 RET는 단위와 normalization이 다릅니다. 각 단계의 peak 위치·support·동일 단위 내 분율로 비교했습니다. Canonical RD는 노출 보정된 두 DN/s 영상의 차입니다. Pair 간격을 곱해 원래 영상 차를 복원할 수 없습니다. Negative RD는 밝기 감소를 뜻하며, 그 자체로 같은 CME에 속함을 입증하지 못합니다.

## 바로 볼 파일

상세 보고서는 `/home/aababc/stereo_cor2_ret/D40A_REPORT.md`에 있습니다.

```bash
P=/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d40a_gaussian_coverage_audit/v01
for pair in 038 039 040; do
  wslview "$P/20101212/figures/Pair${pair}_coverage_dashboard.png"
  wslview "$P/20101212/figures/Pair${pair}_contours.png"
done
wslview "$P/20101212/focused_033_049/rd_age_faded_contours/tracking.gif"
```

| 파일 | 확인할 내용 |
|---|---|
| `20101212/stage_arrays.npz`, `roi_masks.npz` | 실제 signed RD, 전처리, outward/static/RET, Q 분해, alpha, ROI |
| `20101212/temporal_cell_witnesses.csv` | 대표 cell의 velocity, 관측별 기여 및 valid support |
| `20101212/roi_evidence_summary.csv`, `roi_ownership_breakdown.csv` | 단위별 ROI 합과 target/other/background/unexplained 분해 |
| `20101212/angular_original_ownership.csv`, `gaussian_parameters.csv` | full fitted PA Sum, original denominator, PA별 soft weights 및 Gaussian parameters |
| `20101212/focus_spatial_distribution.csv`, `overlay_opacity_audit.csv` | PA·반경 분포와 fixed-scale display suppression |
| `20101212/prior_visualization_inventory.csv` | D29·D36·D36-A·D38·D39·D40 비교 그림의 절대 경로 |
| `complete_scientific_parity.csv`, `verified_exports.csv`, `source.sha256`, `artifacts.sha256` | 보존과 검증 기록 |

## 독립 검토에서 구분할 판단

1. **RET 이전 또는 static 단계에서 사라진 위치**, **RET에는 남았지만 다른 Gaussian·background·unexplained에 배분된 위치**, **T6 Q에는 있으나 낮은 opacity로 잘 안 보이는 위치**를 각각 표시해 주세요. 대표 cell 하나의 결과를 ROI 전체로 일반화하지 말아 주세요.
2. 실제 붉은 polygon을 확보하면 원래 RD에 좌표 정합을 확인한 뒤 같은 분석을 반복해 주세요. 기존 fallback 결과를 보존하고 별도 run ID를 사용합니다. Audit와 figure runner 모두 native Cartesian `[x,y]` vertex 목록을 `--roi-json`으로 받습니다. Polygon run에서 `d40a_analysis.py`의 보조 집계는 기본 wedge를 사용하므로 polygon 결과와 혼용하지 마세요.
3. 시각화 검토에는 **CPA/±σ/±2σ rays + actual Q contours**를 사용하고, direct positive/negative/absolute RD contour를 옆에 비교해 주세요. Rays는 angular model 방향이며 Q contours는 data projection입니다. Relative contour는 약한 map도 강조할 수 있으므로 fixed-scale contour와 함께 확인합니다.
4. 현재 결과로는 Gaussian 폭 확대나 region growing을 바로 정당화하기 어렵습니다. 다음 과학 변경을 제안한다면, 누락 위치와 근거 배열을 먼저 명시하고 temporal/static 억제, angular attribution, display만의 문제를 서로 구분해 주세요.
