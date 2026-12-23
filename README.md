# Monsoon

A global weather model written from scratch, and a machine-learned emulator next to it, both scored on WeatherBench2's 2020 test year.

| part | language | what it does |
|---|---|---|
| `dycore/` | Fortran 2008 + OpenMP | the dynamical core: hydrostatic primitive equations in sigma coordinates on an equiangular **cubed sphere** (C48, about 2°, 20 levels). The wind is a 3D Cartesian vector tangent to the sphere, so one halo exchange (bicubic, from the face that owns each halo point) serves scalars and winds alike, with no rotation between faces. Fourth-order centred differences, RK3, a compact del^4 filter. A C interface for Julia |
| `physics/` | Julia | the parametrizations, process-split every 30 minutes: large-scale condensation, dry convective adjustment, boundary-layer drag and bulk surface fluxes, Newtonian radiation. Also the forecast driver, which calls the Fortran core through `ccall` |
| `emulator/` | Python (PyTorch) | a **GraphCast-style emulator**: encoder, a 12-layer interaction-network processor on an icosahedral multimesh (2562 nodes, 20460 edges over all refinement levels), decoder. It predicts the normalized 6-hour change from the two previous states, trained on ERA5 1990-2017 at 5.625° |
| `eval/` | Python | the data from WeatherBench2, the initial states, and the evaluation: latitude-weighted RMSE of Z500 and T850 against ERA5, persistence and climatology, and WeatherBench2's published scores |
| `server/` | Go (standard library) | the data and tile server: a catalog, point values, 256x256 Web Mercator PNG tiles rendered on demand from the forecast grids, with coastlines from the land-sea mask |
| `web/` | TypeScript, WebGL | the interactive globe: the server's tiles stitched into a texture on a sphere, a field and lead-time picker, drag, zoom, values on click |

## Results

The 2020 test year of WeatherBench2. RMSE against ERA5, latitude-weighted, with squared errors averaged over starts before the square root, as WeatherBench2 does it. Z500 is in m²/s² (geopotential), T850 in K. Full tables: [`results/README.md`](results/README.md).

![RMSE against lead time](results/rmse.png)

**Monsoon at 1.5°**: 52 weekly ten-day forecasts from 00 UTC, run at C48 with 20 levels and interpolated to the 240x121 grid.

| forecast | Z500 d1 | Z500 d3 | Z500 d5 | Z500 d7 | Z500 d10 | T850 d1 | T850 d3 | T850 d5 | T850 d7 | T850 d10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Monsoon (dynamics + physics) | 294 | 541 | 805 | 991 | 1156 | 1.74 | 2.98 | 3.84 | 4.44 | 4.91 |
| persistence | 607 | 960 | 1050 | 1104 | 1123 | 3.06 | 4.37 | 4.64 | 4.75 | 4.82 |
| climatology (1990-2019) | 821 | 818 | 819 | 820 | 820 | 3.45 | 3.43 | 3.43 | 3.46 | 3.43 |
| IFS HRES (published, 732 starts) | 47 | 137 | 305 | 522 | 803 | 0.73 | 1.18 | 1.84 | 2.65 | 3.65 |
| GraphCast (published, 732 starts) | 40 | 124 | 274 | 468 | 732 | 0.52 | 0.95 | 1.56 | 2.34 | 3.36 |

- **Against the simple baselines.** Monsoon beats persistence out to about day 9 on both variables. It beats climatology on Z500 until about day 5 and on T850 until about day 4.
- **Against operational models.** Monsoon is far behind them. At day 5 its Z500 error is 2.6 times that of IFS HRES.
- **The day-1 error.** Much of the day-1 error is already there at hour 0: 216 of the 294 m²/s² on Z500, and 0.69 of the 1.74 K on T850. That part is the initial state: bilinear interpolation to a 2° cube and back, the smoothed orography, and sigma levels with no balance step.

**The physics is worth it.** The ablation uses 13 starts (every fourth), each run with and without the Julia parametrizations:

| forecast | Z500 d1 | Z500 d3 | Z500 d5 | Z500 d7 | Z500 d10 | T850 d1 | T850 d3 | T850 d5 | T850 d7 | T850 d10 |
|---|---|---|---|---|---|---|---|---|---|---|
| dynamics + physics | 293 | 547 | 820 | 1010 | 1166 | 1.74 | 3.00 | 3.87 | 4.48 | 4.98 |
| dynamics only | 290 | 671 | 1048 | 1372 | 1585 | 2.13 | 4.05 | 5.15 | 5.70 | 5.88 |

**The emulator at 5.625°** (64x32): all 732 starts (00 and 12 UTC), compared with the published WeatherBench2 scores at that resolution.

| forecast | Z500 d1 | Z500 d3 | Z500 d5 | Z500 d7 | Z500 d10 | T850 d1 | T850 d3 | T850 d5 | T850 d7 | T850 d10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Monsoon emulator (1.77 M parameters) | 96 | 290 | 517 | 720 | 910 | 0.74 | 1.47 | 2.35 | 3.09 | 3.80 |
| persistence | 579 | 929 | 1022 | 1067 | 1100 | 2.72 | 4.02 | 4.29 | 4.41 | 4.53 |
| climatology | 800 | 801 | 802 | 802 | 803 | 3.24 | 3.24 | 3.24 | 3.24 | 3.24 |
| Keisler 2022 (published) | 57 | 161 | 328 | 522 | 761 | 0.54 | 0.95 | 1.60 | 2.37 | 3.30 |
| GraphCast (published) | 35 | 113 | 258 | 448 | 709 | 0.36 | 0.71 | 1.30 | 2.07 | 3.10 |

The emulator beats persistence at every lead and climatology until about day 8.

- **Against the published models.** It trails Keisler's graph network, which is the closest in spirit, by 1.6x at day 5 on Z500. It trails GraphCast by 2x.
- **Training.** It was trained for 2.3 hours on one RTX 2060: 23000 steps in all, single steps first, then rollouts of 2 to 4 steps. Both published models are far larger and trained far longer.
- **Speed.** A ten-day Monsoon forecast takes about 170 s with 16 OpenMP threads, physics included.

**The metric is checked.** Persistence and climatology computed by `eval/evaluate.py` on all 732 starts reproduce WeatherBench2's published numbers exactly, at both resolutions (see `results/README.md`).

### Limits

- **The starts are not the same.** Monsoon is scored on 52 starts, the published models on 732. The persistence and climatology rows of the Monsoon table use the same 52 starts as Monsoon, so those comparisons are fair. The rows from published models are not on the same starts.
- **The resolution is coarse.** C48 (about 2°), 20 uniform sigma levels, and a 3°-smoothed orography. The del^4 filter is strong (4e15 m⁴/s), stronger still at the top two levels, and it was needed for stability.
- **The physics is simple.** It has no radiation scheme beyond Newtonian relaxation, no moist convection scheme, no clouds and no land-surface model. The boundary layer is bulk drag and a wind-capped bulk flux. The cap was added after a near-surface runaway over the Sahara in the 2020-06-04 forecast.
- **Spurious cold spots.** In a June forecast, a cold spot of about 155 K appeared at the second model level, over Africa. It is not physical, and it has not been tracked down.
- **The emulator is not GraphCast.** It is a GraphCast-shaped model at 5.625° with 29 channels on 5 levels. The published GraphCast row is a reference for the architecture, not a like-for-like comparison.
- **No GPU in the dynamical core.** The core runs on the CPU only, with OpenMP.

## The globe

`eval/export_viz.py` writes one start (2020-07-02 00 UTC) for the globe:
- ERA5;
- Monsoon's Z500, T850, precipitation and Z500 error;
- the emulator's Z500 and T850.

The Go server renders Web Mercator tiles on demand. The globe stitches the zoom-3 tiles into one texture and looks up Mercator in the fragment shader. A click intersects the ray with the sphere and asks the server for the value at that point.

## How it works

**The grid.** Each cube face carries N x N cells in equiangular gnomonic coordinates (α, β). Each point stores its unit position, covariant and contravariant basis vectors (3D, scaled by the Earth's radius) and √g. Halo points are found by extending the face's own coordinates past its edge. Each one is mapped to the face that owns it, and gets 16 bicubic weights there, computed once. Derivatives are fourth order within a face. Gradient, divergence and vorticity use the face's own metric, which stays valid in its halo.

**The equations.** The momentum equation is in vector-invariant form, −(ζ+f) r̂×V − ∇(K+Φ) − RT∇ln pₛ minus vertical advection, projected back onto the tangent plane. The thermodynamic equation carries the κTω/p term, and moisture is advected. Surface pressure comes from the column's mass divergence, and σ̇ from continuity. The geopotential is hydrostatic from the surface up.

**The filter.** The first version built del^4 from the same centred first derivatives as the dynamics. On a collocated grid such a Laplacian cannot see the two-cell checkerboard, and that is exactly the noise that grew at the cube corners and blew up real-data forecasts. The filter is now a compact 5-point Laplacian over the cell area. Steep orography (the Himalaya at 2°) also broke the core, so the initial orography is smoothed with a 3° Gaussian and the surface pressure is adjusted hydrostatically. Both fixes cost accuracy, and the scores include them.

**The emulator** follows GraphCast (Lam et al. 2023) at small scale: one multimesh, latent size 128, and messages passed with `index_add_`. The inputs are the states at t−6h and t (29 channels: z, t, u, v, q at 250/500/700/850/1000 hPa, plus 2 m temperature, mean sea-level pressure and 10 m wind) and the forcings (orography, land-sea mask, cosine of the solar zenith angle, time of year). Training uses one step first, then rollouts of up to 24 hours with the loss on every step, in fp16 on an RTX 2060.

## Building and running

```bash
python eval/fetch_data.py                         # ~12 GB from gs://weatherbench2 (anonymous)
dycore/build.sh && dycore/build/test_dycore       # the core and its tests (MSYS2 UCRT64 gfortran on Windows)
julia physics/test/runtests.jl                    # physics, and the core coupled to it
julia physics/forecast.jl grid --n 48 && python eval/prepare_init.py
eval/run_forecasts.sh                             # 52 ten-day forecasts with physics, 13 without
python emulator/train.py && python emulator/forecast.py --full 2020-07-02T00
python eval/evaluate.py                           # results/README.md, results/rmse.png
python eval/export_viz.py && (cd web && npm ci && npm run build)
(cd server && go run . -data ../run/viz -web ../web)   # then http://localhost:8090
python -m pytest tests && (cd server && go test ./...) && (cd web && npm test)
```

## License

MIT. ERA5 data: Copernicus Climate Change Service, through WeatherBench2.

---

[Commit history](https://github.com/YUStulinu/Monsoon/commits/main/) · [Contributors](https://github.com/YUStulinu/Monsoon/graphs/contributors)
