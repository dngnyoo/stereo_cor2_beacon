# RET Next Experiment Plan: D2-H Curved Gaussian Fitting

**Status:** Planned (Not Implemented)

## 1. Motivation
`RET-D2-G` demonstrated that flat-radius axis-aligned and full-covariance Gaussians leave ~11% normalized residual error along curved CME flanks (`20101212` Pair 34 `L_norm = 0.1161`, `G-S09` `L_norm = 0.1135`) and that a fixed-radius angular profile can show a deep valley even when the full `(PA, r)` evidence remains connected along a curved arc (Pair 36).

## 2. Proposed Curved-Front Model
Replace the constant radial center $\mu_r$ with a PA-dependent quadratic ridge:
$$G(\theta, r) = A \exp\left[-\frac{(\Delta\theta)^2}{2\sigma_\theta^2} - \frac{(r - f(\theta))^2}{2\sigma_r^2}\right], \qquad f(\theta) = r_0 + b\,\Delta\theta + c\,(\Delta\theta)^2$$

## 3. Variants to Compare
- **H0**: Existing axis-aligned Gaussian (`D2-G` baseline).
- **H1**: Full-covariance Gaussian (`D2-G` tilted baseline).
- **H2**: Curved Gaussian ($f(\theta) = r_0 + b\,\Delta\theta + c\,(\Delta\theta)^2$).
- **H3**: Curved Gaussian with joint velocity consistency (exploratory extension).

## 4. Priorities & Guardrails
1. Reduce residual error along curved CME flanks (`20101212` Pair 34/36, `G-S09`).
2. Test whether one curved model consolidates `T7/T8` while preserving slower inner `T9` as a distinct component.
3. Evaluate fitting-domain $\Omega$ sensitivity and peak-balanced normalized residual diagnostics (to prevent `G-S08/G-S14` weak-peak false consolidation).
4. Keep `20240510` NE CME as the negative control against over-merging.
5. Do not introduce arbitrary merge thresholds or modify the production tracker until validated.
