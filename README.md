# AI-Based Dopant Diffusion Profile Prediction

A neural surrogate and Physics-Informed Neural Network (PINN) study of dopant diffusion in silicon. The project predicts full dopant concentration-vs-depth profiles from compact process parameters, analyzes the underlying diffusion physics (Fick's second law), and validates the result against independent Sentaurus TCAD simulations.

> **Headline result:** R² = 0.9999 on held-out MATLAB profiles, but R² = −1.00 on independent TCAD profiles. The model is a high-accuracy surrogate for the MATLAB-generated domain, **not** a validated TCAD replacement. Both numbers are reported on purpose.

## Overview

Dopant distribution after implantation and anneal determines junction depth, carrier concentration and device behavior. Full TCAD simulation is accurate but expensive when thousands of process conditions must be explored. This project builds a fast surrogate and tests how far it can be trusted.

The work has four parts:

1. **Synthetic data generation** in MATLAB: 5,000 diffusion profiles across B, P, As and Sb.
2. **Multi-profile neural network** that maps process parameters to a 200-point log₁₀ concentration profile.
3. **PINN / PDE experiments** on the diffusion equation, including strong-form (supervised + physics, learnable D, alternating) and weak-form approaches for estimating the diffusion coefficient D.
4. **Independent validation** with 192 Sentaurus TCAD boron scenarios, plus a **Streamlit** app for interactive inference.

## Physics

Under constant diffusivity, concentration C(x, t) follows Fick's second law:

```
∂C/∂t = D · ∂²C/∂x²
```

The PINN residual is `R_PDE = C_t − D·C_xx`. The reference case is boron at 1000 °C, 3600 s, with D ≈ 1.5289×10⁻¹⁴ cm²/s.

## Dataset

| Property | Value |
|---|---|
| Profiles | 5,000 (1,250 each of B, P, As, Sb) |
| Points per profile | 200 depth samples (1,000,000 rows) |
| Temperature | 700–1200 °C |
| Anneal time | 60–28,800 s |
| Dose | 1×10¹³–5×10¹⁵ cm⁻² |
| Projected range Rp | 0.03–0.25 µm |
| Straggle σ | 0.006–0.0875 µm |
| Split (by profile) | 3,999 train / 501 val / 500 test |

Splitting is done on profile identifiers so the 200 points of one case never leak across splits.

## Model

- **Input (9 features, order matters):**
  `[B, P, As, Sb, log10(dose_cm2), Rp_um, sigma_um, temperature_C, log10(time_s)]`
- The four dopant one-hot values stay 0/1. Only the five continuous features are standardized, using saved mean and scale arrays.
- **Output:** 200-point `log10(C)` profile.
- **Saved model:** `final_dopant_profile_model.keras`

> **Feature order is part of the model.** An early validator put numeric features before the one-hot block and produced errors of several log₁₀ units. After fixing it, predictions matched saved test predictions to a mean absolute difference of ~0.0005 log₁₀ units. Keep a self-check like this in any new inference path.

## Results

### Held-out MATLAB test set (500 profiles)

| Metric | Value |
|---|---|
| R² | 0.99990345 |
| MAE (log₁₀ C) | 0.04590 |
| RMSE (log₁₀ C) | 0.08301 |

| Dopant | R² |
|---|---|
| B | 0.999918 |
| P | 0.999911 |
| As | 0.999892 |
| Sb | 0.999874 |

### Independent Sentaurus TCAD validation (192 boron scenarios, 3,840 points)

| Metric | Value |
|---|---|
| R² | −1.00174 |
| MAE (log₁₀ C) | 1.98024 |
| RMSE (log₁₀ C) | 3.71948 |

Setup: dose 1×10¹⁴ cm⁻², 30 keV, 850–1000 °C, 10–30 min, tilt 0–7°, rotation 0° or 90°. Rp and σ were derived from the as-implanted profile via concentration-weighted moments.

Of the 192 cases, 70 have effective σ above the MATLAB training maximum, but the remaining 122 in-range cases are still negative (R² = −1.20). Extrapolation alone does not explain the gap; the simulators and the compact feature representation differ more fundamentally.

### PINN / diffusion-coefficient recovery

| Experiment | Recovered D error | Profile fit |
|---|---|---|
| v5 learnable-D (log PDE) | 10.52% | R² 0.999724 |
| v6 supervised + physics | 7.06% | R² 0.999987 |
| v7 linear learnable-D | 39.19% | norm. R² 0.998885 |
| v8 alternating | 13.75% | norm. R² 0.999493 |
| v9 weak-form | 10.53% | norm. R² 0.999729 |
| Raw-data weak-form control | ~0.032% | n/a |

**Takeaway:** a profile can fit almost perfectly while D stays biased. The weak-form estimator on raw transient data recovers D almost exactly, so the remaining bias comes from the learned neural representation, not from the PDE or the weak-form idea.

## Streamlit app

Pages: Home, Simulator, Results, Validation, About. The Simulator takes dopant, dose, Rp, σ, temperature and time, returns an interactive 200-point profile, and exports CSV. The app is **inference-only**: it loads the saved Keras model and scaler arrays and never retrains.

```bash
pip install -r requirements.txt
streamlit run app.py
```

(Adjust the entry-point filename to match your repository.)

## Tech stack

MATLAB (data generation), Python, TensorFlow/Keras (model), NumPy (PDE analysis), Sentaurus TCAD (validation), Streamlit (UI). Trained on an NVIDIA RTX 3050; inference runs on a standard Python runtime.

## Limitations

- Does not transfer to independent TCAD data (negative R²); not a TCAD replacement.
- TCAD inputs use moment-derived Rp and σ, not exact generator variables.
- Implant energy, tilt and rotation are not model inputs.
- Accurate profile reconstruction does not guarantee accurate D recovery.
- Training data covers a simplified constant-D MATLAB diffusion family.

## Future work

- Add TCAD profiles to training and build a multi-fidelity model.
- Include energy, tilt and rotation as explicit inputs.
- Use richer profile descriptors or the full as-implanted profile.
- Validate with simulator-held-out splits.
- Explore domain adaptation and physics-constrained latent representations.
- Improve D recovery with uncertainty estimation and identifiability analysis.
