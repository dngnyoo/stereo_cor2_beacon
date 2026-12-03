# D40 Negative Bridge handover

D39는 frozen D38 M0/M4/M5 membership의 patch-free 표현을 저장했다. D40 scoring, eligibility 또는 association은 구현하지 않았다. 다음 실험의 precision-first reference는 original F3 + M0/C2다. M4/M5는 sensitivity inputs로 사용할 수 있다.

## 실제 관측과 공간 배열

기준 디렉터리는 아래와 같다.

```text
/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d39_patch_free_accumulation/v01/
```

- 날짜별 signed_rd_and_candidates.npz의 canonical_signed/canonical_valid는 원래 north-up RD와 pixel validity다. signed_polar는 D38의 native PA-radius signed RD, ret_valid는 D32 B2 publication validity다. 단위는 노출 보정된 두 영상의 DN/s 차이다. Canonical preprocessing은 pair cadence로 나누지 않는다. rd_seconds를 곱한 legacy delta-DN 배열은 cadence-weighted diagnostic일 뿐 원래 영상 차를 복원하지 않는다. pair, UTC(ns), solar center, radius(px/Rsun), target flags가 연결 키다. 같은 날짜의 geometry.json에 공통 WCS와 pixel scale이 있다.
- shared_rd_observations.csv에 이전/현재 RD의 시작·끝 FITS 원본, UTC, exposure, original identity match, QC, reset, 거리와 시간이 있다. D38에서 336 adjacent pairs 중 정확히 328개가 같은 원본을 공유했고, 315개가 bridge에 유효했다. Pair 번호 인접성이나 nominal UTC만으로 공유 관측을 판정하지 않는다.
- p{pair}_q, p{pair}_w, p{pair}_parameters는 **해당 관측의 모든 accepted-by-fit Gaussian slots** 순서다. Confirmed membership이 없던 slot도 포함한다. p{pair}_background_weight/p{pair}_unexplained_weight는 보완 항이다.
- 날짜/모드/track_membership.csv에는 0-based frame/slot, Track ID, historical witness 여부 및 publication frame이 있다. 날짜/모드/tracks/Txxxx/observations.npz는 frame order, W, 실제 polar/cartesian Q·positive·negative를 저장한다. Absolute=positive+negative, signed=positive−negative다.
- 원본 D38 날짜/G0/decisions.jsonl.gz에서 M0/M4/M5의 현재 motion model, trial corridor와 C2 decision을 유지한다. 날짜/모드/track_observation_measurements.csv에는 accepted model radius 및 velocity와 Q/RD radial descriptors가 있다.
- 20101212의 각 모드 D40_bridge_fields.npz에는 Pairs 030–050에서 바로 이전 관측의 confirmed owner에 대한 p{pair}_t{track}_B0 및 B1과 current candidate별 positive/negative RD가 있다. D40_candidates.csv에는 current association이 없는 후보도 포함된다. 같은 frame의 p{pair}_q와 p{pair}_w를 join해 current candidate와 signed components를 복원할 수 있다.
- Track별 bridge_representations.npz는 두 연속 accepted witnesses 사이의 bridge를 별도 보존한다. Frame, polar/cartesian per-pair maps, sum/max/valid-support mean을 포함한다. 이 retrospective 자료의 membership은 online scoring의 future input으로 사용하면 안 된다.

## Bridge 의미와 실패 사례

B0 = min(W_prev × P_prev, N_curr), B1 = W_prev × min(P_prev, N_curr)이다. 둘은 서로 다르다. N_curr는 negative magnitude이며, P_prev와 N_curr는 동일 위치에서 비교한다. D39에서는 이전 위치를 outward shift하지 않았다. Native PA-radius와 canonical Cartesian의 공통 valid 영역을 따로 유지한다. Nonshared original, QC failure 및 gap은 missing이다.

한 원본 I_b가 이전 difference에서 양의 부호, 현재 difference에서 음의 부호로 나타난다. 그러므로 밝은 transient 또는 stationary 변화도 강한 bridge를 만들 수 있다. 현재 exterior positive를 함께 보아도 독립적인 다른 구조가 우연히 등장하면 오인할 수 있다. D38 artifact control은 실제 outward fixture보다 bridge가 더 컸고, unrelated-current-bright control은 bridge와 외측 positive를 동시에 만들었다. 같은 PA에서 다른 반경의 RD에 Gaussian W가 전달될 수 있으므로 단독 angular overlap도 identity 증거가 아니다.

D39 synthetic_intensity_representation.npz의 original intensity sequences, signed rates 및 truth masks로 shared/nonshared chronology, unequal intervals, missing coverage, 취소, shared-image artifact를 다시 검사할 수 있다. D38 synthetic/polarity_bridge_controls.npz도 보존돼 있다. 각 raw input field의 단위 및 cast는 source와 metadata에 기록돼 있다.

## Causal fixtures

20101212 Pair 034의 online은 이후 035 main birth witness backfill을 포함하지 않는다. Pair 035부터는 확인된 033/034 witnesses를 causal하게 포함할 수 있다. Pair 038의 M0 main Gaussian은 후보로는 있지만 T5 membership이 없으며, M4/M5에서는 해당 현재 observation이 accepted state다. 동일한 원래 Gaussian maps를 다른 frozen membership 아래 비교할 때 유용하다. focused_causal_backfill.csv와 mode별 online_digest.json에 prefix test가 기록돼 있다. 후속 observation이나 final delayed ledger를 current association의 입력에 섞지 않는다.
