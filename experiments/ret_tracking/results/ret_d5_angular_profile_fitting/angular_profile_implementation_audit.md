# RET-D5 Angular Evidence Profile implementation audit

| 소스 | 계산과 표시 |
| --- | --- |
| `d1_score_volume_engine.py::compute_d1_projections` | `p_r`은 현재 valid와 positive velocity sample의 max. `a_t`는 valid radial max. `run_d1_real_data_evaluation.py`의 Angular Score Profile panel이 이를 표시한다. |
| `d1d_differential_engine.py`, `d1e_best_static_engine.py::compute_d1e_projections` | Signed outward differential volume의 r/v max인 `a_d`, argmax provenance 포함. Invalid angular support는 NaN. 양수 위주 분석의 대응 식은 `max(0,a_d)`. |
| `d1f_temporal_decay_engine.py::compute_d1f_volumes_at_t` 및 `run_d1f_d2_real_data_pipeline.py` | F1은 temporal weight가 적용된 `d_neff`를 만들고 D2 localization에 전달한다. 별도의 F1 angular smoothing/fitting 단계가 없다. Fig. pipeline은 positive projection의 Cartesian/PA-radius panel과 관측 tracks를 표시한다. |
| `d2_continuous_localization.py::compute_d2_projections` | `a_max=max_r p_d_pos`가 D5 P0와 일치한다. `a_int`는 이름과 달리 valid radial count로 나눈 mean이다. `extract_cme_candidates_at_t`의 circular-padded 2-D Gaussian smoothing, 7×5 local maximum, score gate와 PA/r suppression은 candidate 추출에만 사용된다. |
| `ret_evidence_engine.py::accumulate_radial_evidence`, `visualize_results.py`, `run_ret_v1_experiment.py`, `run_st0_spatiotemporal_exploration.py` | 문자 그대로 “Angular Evidence Profile”이란 제목을 붙인 초기 RET/ST0 plot은 원시/누적 polar evidence의 radial sum × dr, 선택적 valid-length normalization 및 circular Gaussian smoothing을 사용한다. D1-F1의 positive differential max와 출처·수학이 다르다. Legacy `detect_angular_candidates`는 periodic padding 후 prominence/distance 방식의 `find_peaks`와 `peak_widths`를 사용한다. |

D1 및 D1-E archive에는 `a_t`, `a_d` 계열이 있다. 이 값의 source는 각각 D1 score 및 이전 D1-E differential이라 F1 profile로 대체하지 않았다. 이 환경의 D1-F1 `score_projections/`는 비어 있었다. D2-J `20101212/display.npz`의 `maps[:,0]`와 `valid`가 필요한 F1 R0 positive projection을 제공한다. P0는 `compute_d2_projections`의 `a_max`를, 이미 max-reduced된 positive map을 singleton outward axis로 전달해 재사용했다. 이 호출의 velocity label과 argmax provenance는 사용하지 않았다. Cached p와 같은 dtype의 masked radial max와 elementwise exact 일치를 확인했다. P1만 valid radius sum으로 새로 계산했다. No support는 NaN이며 partial radial support를 CSV에 남겼다.

조사한 D1–D1-F1 production path에는 이 angular profile의 1-D Gaussian mixture fit이 없다. D5는 D2-H의 circular PA difference와 bounded least-squares 관례를 재사용한다. Observed 1-D peak count는 unsmoothed valid samples의 circular local maxima다. Missing-bin 경계에 인접한 maxima를 제외하고 prominence threshold는 적용하지 않았다. 이 수치는 기존 D2 2-D candidate count와 다르다.
