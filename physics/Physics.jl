"""
The physical parametrizations, applied to columns between dynamics steps
(process splitting). Simple on purpose, each with one clear role:

- large-scale condensation: supersaturation condenses, its latent heat warms the air;
- dry convective adjustment: unstable layers are mixed back to neutral;
- the boundary layer: drag on the wind (bulk quadratic drag at the surface, a
  Held-Suarez linear profile above, both stronger over land)
  and bulk sensible and latent heat fluxes from a surface whose temperature is
  held at its initial value;
- radiation: Newtonian relaxation of temperature toward the initial zonal mean.

Columns are views into (i, j, face, level) arrays; level 1 is the top.
"""
module Physics

export Params, saturation_q, condense!, adjust!, step_column!, step!

const RD = 287.04
const RV = 461.5
const CP = 1004.64
const LV = 2.501e6
const G = 9.80616
const KAPPA = RD / CP

Base.@kwdef struct Params
    drag_per_day::Float64 = 1.0      # at the surface, ocean; land x2
    sigma_b::Float64 = 0.7           # top of the boundary layer (Held-Suarez)
    ch::Float64 = 1.3e-3             # bulk transfer coefficient, heat and moisture
    cd::Float64 = 1.5e-3             # bulk drag coefficient over the sea (land x2)
    flux_wind_max::Float64 = 20.0    # m/s
    land_wetness::Float64 = 0.3      # evaporation over land relative to the sea
    tau_rad_days::Float64 = 15.0     # Newtonian cooling time scale
end

"saturation specific humidity (Tetens over water), kg/kg"
function saturation_q(t, p)
    es = 610.78 * exp(17.27 * (t - 273.16) / (t - 35.86))
    0.622 * es / max(p - 0.378 * es, 1.0)
end

"condense supersaturation at each level; returns the precipitation (kg/m2)"
function condense!(t, q, p, dp)
    precip = 0.0
    for k in eachindex(t)
        qs = saturation_q(t[k], p[k])
        q[k] > qs || continue
        # Newton on q - qs(T) = 0 along T + L q / cp = const
        for _ in 1:4
            qs = saturation_q(t[k], p[k])
            dqs = qs * 17.27 * (273.16 - 35.86) / (t[k] - 35.86)^2
            d = (q[k] - qs) / (1 + LV / CP * dqs)
            q[k] -= d
            t[k] += LV / CP * d
            precip += d * dp[k] / G
        end
    end
    precip
end

"""
Dry convective adjustment: from the bottom up, layers join mixed groups until
potential temperature no longer decreases with height. Each group takes the
potential temperature that keeps its enthalpy (sum of T dp).
"""
function adjust!(t, p, dp)
    n = length(t)
    pk = [(p[k] / 1e5)^KAPPA for k in 1:n]
    # groups as (top, bottom, theta), bottom group first
    groups = Tuple{Int,Int,Float64}[]
    for k in n:-1:1
        top, bot, th = k, k, t[k] / pk[k]
        while !isempty(groups) && th < groups[end][3] - 1e-9
            _, gb, _ = pop!(groups)
            bot = gb
            th = sum(t[m] * dp[m] for m in top:bot) / sum(pk[m] * dp[m] for m in top:bot)
            for m in top:bot
                t[m] = th * pk[m]
            end
        end
        push!(groups, (top, bot, th))
    end
end

"""
One column over dt seconds. v is (nlev, 3), the Cartesian wind; sigma are the
full levels, dsig the thicknesses; ts the surface temperature, land in [0, 1],
tref the radiative target profile. Returns the precipitation (kg/m2).
"""
function step_column!(v, t, q, ps, sigma, dsig, ts, land, tref, dt, pr::Params)
    nl = length(t)
    p = sigma .* ps
    dp = dsig .* ps
    # radiation
    t .+= dt .* (tref .- t) ./ (pr.tau_rad_days * 86400)
    # boundary-layer drag (Held-Suarez profile)
    kf = pr.drag_per_day / 86400 * (1 + land)
    for k in 1:nl
        w = max(0.0, (sigma[k] - pr.sigma_b) / (1 - pr.sigma_b))
        f = exp(-dt * kf * w)
        for c in 1:3
            v[k, c] *= f
        end
    end
    # surface fluxes into the lowest layer (implicit in the air-surface difference)
    speed = sqrt(v[nl, 1]^2 + v[nl, 2]^2 + v[nl, 3]^2)
    rho = p[nl] / (RD * t[nl])
    # bulk (quadratic) surface drag on the lowest layer, implicit
    fd = 1 / (1 + dt * G * rho * pr.cd * (1 + land) * speed / dp[nl])
    for c in 1:3
        v[nl, c] *= fd
    end
    # the heat and moisture exchange: the wind capped, so a runaway wind
    # cannot feed itself through the fluxes
    speed = min(speed, pr.flux_wind_max) + 1.0
    tsa = ts * (p[nl] / ps)^KAPPA            # the surface temperature brought to the layer's pressure
    rate = G * rho * pr.ch * speed / dp[nl]   # 1/s
    a = 1 - exp(-dt * rate)
    t[nl] += a * (tsa - t[nl])
    qs = saturation_q(ts, ps)
    wet = land * pr.land_wetness + (1 - land)
    q[nl] += a * wet * max(qs - q[nl], 0.0)
    adjust!(t, p, dp)
    condense!(t, q, p, dp)
end

"""
All columns of the state arrays (i, j, face, level), and ps (i, j, face).
Returns the total precipitation per column (kg/m2) in `precip`.
"""
function step!(vx, vy, vz, t, q, ps, sigma, dsig, ts, land, tref, dt, pr::Params, precip)
    n1, n2, nf, nl = size(t)
    Threads.@threads for f in 1:nf
        v = zeros(nl, 3)
        tc = zeros(nl)
        qc = zeros(nl)
        rc = zeros(nl)
        for j in 1:n2, i in 1:n1
            for k in 1:nl
                v[k, 1] = vx[i, j, f, k]; v[k, 2] = vy[i, j, f, k]; v[k, 3] = vz[i, j, f, k]
                tc[k] = t[i, j, f, k]; qc[k] = q[i, j, f, k]; rc[k] = tref[i, j, f, k]
            end
            precip[i, j, f] += step_column!(v, tc, qc, ps[i, j, f], sigma, dsig, ts[i, j, f], land[i, j, f], rc, dt, pr)
            for k in 1:nl
                vx[i, j, f, k] = v[k, 1]; vy[i, j, f, k] = v[k, 2]; vz[i, j, f, k] = v[k, 3]
                t[i, j, f, k] = tc[k]; q[i, j, f, k] = qc[k]
            end
        end
    end
end

end # module
