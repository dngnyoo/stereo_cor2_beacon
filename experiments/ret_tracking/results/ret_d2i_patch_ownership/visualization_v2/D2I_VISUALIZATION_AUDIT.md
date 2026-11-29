# D2-I 시각화 감사 및 교정

## 적용 기준

보호된 main **c3de6e322c551d5162e26dce44b0ea0c432f48a2**의 소스에서 standard tracking 호출 경로를 확인했다. full orchestrator의 tracking stage는 standard_full_visualization.render_full_stage → tracking_diagnostics.save_tracking_diagnostics를 사용한다. 같은 좌표계의 방법 간 비교는 tracking_comparison.compare_tracking에서 확인했다. Main에는 tracking 상세 그림과 segmentation 제품 그림에 각각 다른 extent와 annotation이 있다. D2-I는 64×64 P04 track ownership이므로 **tracking 좌표계와 track annotation**을 사용했다.

Main과 동일한 RET 모듈의 get_rd_cmap, prepare_rd, track_color, _frame_tracks, compute_wcs_rasters, GIF_DURATION_MS를 재사용했다. 기존 renderer와 결과는 재현용으로 보존했다. 새 renderer는 RD, QC/manifest, patch states, 저장된 owner grids, track table, evidence 배열을 read-only로 읽는다. 세 날짜의 D1/D2-I 과학 계산은 실행하지 않았다.

## Discrepancy table

| 항목 | Main 구현 | 기존 D2-I | 차이 및 V2 교정 | 소스 파일 / 함수 |
|---|---|---|---|---|
| RD 입력 | preprocessing의 north_up_RD_DNs_per_second.npy 및 north_up_pair_valid_masks.npy | live loader의 frame_cache에서 RD를 읽고 그림 변환 시 val을 적용하지 않음 | 같은 DN/s 파일을 직접 읽고 pair ID·UTC timestamp를 대조. 비유한 픽셀도 mask | rd_diagnostics.py · save_rd_diagnostics, tracking_diagnostics.py · save_tracking_diagnostics |
| Contrast와 colormap | 선형 고정 −600…+600 DN/s, coolwarm, invalid black | 날짜별 abs RD 99.7 percentile, grayscale, NaN에만 검정 적용 | 고정 scale·signed coolwarm·black invalid 공통 적용. 범위를 넘는 값은 endpoint 색으로 표시 | stages/segmentation/visualization.py · VMIN_RD/VMAX_RD, get_rd_cmap, prepare_rd |
| Orientation 및 좌표 | origin=lower, pixel center 정수. WCS 태양 중심에서 x=sx−r sin(PA), y=sy+r cos(PA) | PIL의 row 반전, 별도 수동 screen 좌표와 patch center 근사 | Matplotlib origin=lower, WCS 중심과 원래 patch center geometry를 공통 사용 | tracking_diagnostics.py · save_tracking_diagnostics, tracking_comparison.py · _frame_tracks |
| Extent·aspect·sampling | tracking은 −0.5…255.5, equal aspect. tracking comparison 및 family base는 nearest. 단일 detection/tracking renderer는 imshow 기본 interpolation 사용 | PIL 256×256 또는 확대 raster, axis·단위 생략 | tracking extent·equal aspect·nearest와 DN/s colorbar 채택. native pixel은 검증에서 정확히 일치. segmentation 제품의 0…256 extent는 별도 좌표 표현 | tracking_comparison.py · compare_tracking, family_stage_diagnostics.py · _base, stages/segmentation/visualization.py · draw_rd_background |
| Occulter·FOV | tracking RD는 저장된 valid mask를 직접 적용. segmentation의 draw_solar_references는 WCS 기반 occulter·outer FOV와 30 px birth gate 안내선을 별도 표시 | 저장된 valid mask가 RD 표시 배경을 제한하지 않음 | 저장된 mask만 RD에 적용, 별도 원형 clipping 또는 birth gate 가이드로 tracking 패널을 바꾸지 않음 | tracking_diagnostics.py · save_tracking_diagnostics, stages/segmentation/visualization.py · draw_solar_references |
| Detected patches | state==1인 셀의 4×4 magenta outline, 좌하단 (4x−0.5,4y−0.5), linewidth 0.65 / alpha 0.9. 설정된 outer-floor reference circles는 cyan | 흑백 채움 mask를 RD와 분리 | 동일 RD에 정확한 patch rectangle. D4 outer_p95 입력은 저장된 88/116 px 가이드 사용. C0 Pair 36의 metadata에는 outer-floor 가이드 없음 | detection_diagnostics.py · save_detection_diagnostics |
| Track mask, 색, 라벨 | 4i+1.5 grid center에서 level 0.5 contour. 단일 pipeline tracking은 family_colors.track_color, 검정 stroke ID/PA/front 라벨. 과거 two-run comparison은 tab20 | 커스텀 밝은 HSV, 불투명에 가까운 patch fill, gray unassigned, patch 안 근사 위치에 ID | 표준 single-run track_color와 contour, ID/PA/front 라벨 사용. 네 ownership 패널 모두 같은 RD와 axes 사용. 미할당은 RD를 그대로 드러냄 | tracking_diagnostics.py · save_tracking_diagnostics, family_colors.py · track_color, tracking_comparison.py · compare_tracking |
| CPA·PA edges | owned patch-center PA들의 minimal circular enclosing arc 두 solid edges, tracked CPA dashed 및 관측 CPA fallback | saved pixel-footprint PA 및 CPA의 같은 스타일 ray | 소유 patch 중심의 PA edges와 saved D2 tracked CPA를 사용하는 표준 표현. v2의 시각화용 geometry이며 기존 정량 geometry는 유지 | tracking_diagnostics.py · save_tracking_diagnostics, tracking_comparison.py · _frame_tracks |
| Leading front | 가장 바깥쪽 소유 patch의 r에서 circular front arc, 그 patch 중심에 yellow star. Track마다 한 세트 | I3의 valid 픽셀을 PA별로 고른 흰 점, arc 없음 | 표준 arc와 yellow star. Arc는 patch-derived 대표 radius를 표시하는 annotation이다. C에서 저장된 D2 velocity도 함께 표시 | tracking_diagnostics.py · save_tracking_diagnostics, tracking_comparison.py · _frame_tracks |
| Family ownership | Gates는 FAM_T ID / admitted 색, rejected gray 및 size-qualification line style. Recovery는 observed contour와 recovered-only dashed/반투명, overlap magenta | D2-I track fill과 gray unassigned를 사용 | D2-I는 track ownership 단계이므로 admission, recovery, family label을 표시하지 않음 | family_stage_diagnostics.py · render_stage, _contour, _annotate |
| Segmentation | 저장된 admitted family 256×256 pixel mask와 contour; 일부 단계는 overlay fill과 recovered support guide. 제품 그림의 예측 track annotation은 [PRED]로 구분하는 별도 helper | original patch fill과 실험용 front 점 | 원본 P04 ownership contour만 표시. Segmented/recovered pixel mask를 가정하거나 예측 track을 observed로 표시하지 않음 | family_stage_diagnostics.py · render_stage, stages/segmentation/visualization.py · draw_family_annotations, draw_track_annotations, _save_science_frame |
| 시간·QC·unavailable | pair ID, manifest UTC, 그대로의 detector status. raw state −1은 detected 아님. tracking은 날짜별 선택, observed owner만 외곽선 | 자체 banner 및 전체 시퀀스, raw RD valid 표현 누락 | Pair·UTC·QC를 원본에서 읽고 EVALUATION/WARMUP 구분 유지. Rejected/unavailable에도 유효한 RD 배경은 남기며 검출·owner로 표시하지 않음 | detection_diagnostics.py · save_detection_diagnostics, tracking_diagnostics.py · save_tracking_diagnostics, live_tracking_input.py · load_live_tracking_input |
| Animation/export | canonical tracking은 chronological PNG. segmentation 제품 GIF 및 external validation helper는 PNG 입력, 500 ms, loop 0. 별도 historical tracking experiments에는 400–600 ms 예가 존재 | 자체 250 ms GIF, 선택 PNG만 보존 | A/B/C layout과 기존 전체 범위를 유지하며 canonical 500 ms GIF duration 사용. 모든 PNG, chronological contact sheets 및 날짜별 ZIP 저장 | tracking_diagnostics.py · save_tracking_diagnostics, stages/segmentation/visualization.py · create_visualizations, external_validation_visualization.py · gif |
| Polar evidence | Main에는 RET polar evidence 패널 없음 | 별도 magma, 날짜별 공통 evidence scale | 기존 RET 데이터, mask, scale 보존. Cartesian I3 패널만 공통 tracking renderer 사용 | RET render_d2i_patch_ownership.py · polar_panel, run |

## 정적 검증

| 날짜 · Pair | 검증한 RD 패널 | 패널당 RD 픽셀 | 일치한 원본 patch 사각형 |
|---|---:|---:|---:|
| 20101212 · 36 | 6 | 65,536 | 175 |
| 20240503 · 103 | 6 | 65,536 | 176 |
| 20240510 · 134 | 6 | 65,536 | 153 |

보호된 main의 실제 save_detection_diagnostics를 임시 디렉터리에 복제한 **해당 관측의 저장 배열**로 실행했다. Canonical detection 그림에서 재계산이 필요한 중간 P04 score 패널만 메모리에서 비활성화했다. Main의 RD와 activated patch plotting은 원래 코드를 그대로 실행했다. 이후 corrected A의 6개 RD image artist를 canonical plot과 비교해 유효 mask, valid RD 값, native RGBA, color limits, origin, extent가 모두 동일함을 확인했다. Main과 V2의 rectangle vertices 전체와 조건부 floor-ring center/radius도 정확히 일치했다. 보호된 main의 별도 save_rd_diagnostics 출력과도 native RGBA, extent, nearest interpolation이 모두 동일했다. 세 시퀀스에서 VALID 이외 상태의 detection patch와 owner는 모두 0이었다. 이 비교는 native background와 overlay 좌표에 대한 검사다. 레이아웃과 annotation이 다른 전체 PNG의 파일 바이트는 동일성을 비교하는 대상이 아니다.

- [Pair 36 main RD](validation/20101212_pair36_canonical_rd.png) · [Main detection](validation/20101212_pair36_canonical_detection.png) · [V2 comparison](validation/20101212_pair36_corrected_comparison.png) · [V2 tracking](validation/20101212_pair36_corrected_tracking.png)
- [Pair 103 main RD](validation/20240503_pair103_canonical_rd.png) · [Main detection](validation/20240503_pair103_canonical_detection.png) · [V2 comparison](validation/20240503_pair103_corrected_comparison.png) · [V2 tracking](validation/20240503_pair103_corrected_tracking.png)
- [Pair 134 main RD](validation/20240510_pair134_canonical_rd.png) · [Main detection](validation/20240510_pair134_canonical_detection.png) · [V2 comparison](validation/20240510_pair134_corrected_comparison.png) · [V2 tracking](validation/20240510_pair134_corrected_tracking.png)

## Export

| Dataset | 관측 수 | A/B/C PNG | GIF | Contact sheet | Frame ZIP |
|---|---:|---:|---:|---:|---|
| 20101212 | 63 | 189 | 3 | 9 | [20101212 PNG](archives/20101212_PNG_frames.zip) |
| 20240503 | 138 | 414 | 3 | 18 | [20240503 PNG](archives/20240503_PNG_frames.zip) |
| 20240510 | 138 | 414 | 3 | 18 | [20240510 PNG](archives/20240510_PNG_frames.zip) |

날짜별 ZIP에는 A/B/C의 PNG와 pair·timestamp·QC·subset을 연결하는 manifest.csv가 들어 있다. 각 contact sheet는 시간 순서로 최대 24개 frame을 보여준다. GIF는 indexed color로 인코딩되므로 native 색상을 확인할 때는 PNG를 기준으로 삼는다. [Export 검증 로그](EXPORT_VERIFICATION.log)

~~~bash
cd /home/aababc/stereo_cor2_ret
OUT="$PWD/experiments/ret_tracking/results/ret_d2i_patch_ownership/visualization_v2"
for dir in validation animations frames contact_sheets archives; do
  explorer.exe "$(wslpath -w "$OUT/$dir")"
done
~~~

재현 명령은 저장소 루트에서 기존 Python으로 experiments.ret_tracking.render_d2i_visualization_v2 모듈의 validate를 세 날짜에 실행한 뒤, 같은 날짜에 export를 실행한다. Export는 날짜별 frame 폴더가 있으면 덮어쓰기 없이 중단한다.
