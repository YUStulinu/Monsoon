# Tests of the parametrizations: conservation and the direction of each process.
using Test
include(joinpath(@__DIR__, "..", "Physics.jl"))
using .Physics

const CP = 1004.64
const LV = 2.501e6
const lib = joinpath(@__DIR__, "..", "..", "dycore", "build", Sys.iswindows() ? "libmonsoon.dll" : "libmonsoon.so")

@testset "Physics" begin
    @testset "saturation" begin
        # about 3.8 g/kg at 0 C and 1000 hPa, 27 g/kg at 30 C
        @test isapprox(saturation_q(273.16, 1e5), 3.8e-3, rtol = 0.05)
        @test isapprox(saturation_q(303.15, 1e5), 27.0e-3, rtol = 0.06)
        @test saturation_q(280.0, 5e4) > saturation_q(280.0, 1e5)
    end

    @testset "condensation conserves moist enthalpy and ends at saturation" begin
        t = [280.0, 290.0]
        q = [0.010, 0.020]
        p = [8e4, 9e4]
        dp = [1e4, 1e4]
        h0 = sum((CP .* t .+ LV .* q) .* dp)
        pr = condense!(t, q, p, dp)
        @test pr > 0
        @test isapprox(sum((CP .* t .+ LV .* q) .* dp), h0, rtol = 1e-9)
        for k in 1:2
            @test isapprox(q[k], saturation_q(t[k], p[k]), rtol = 0.02)
        end
        # unsaturated air is left alone
        t2 = [280.0]; q2 = [0.001]
        @test condense!(t2, q2, [9e4], [1e4]) == 0 && t2 == [280.0]
    end

    @testset "dry adjustment removes instability and conserves enthalpy" begin
        p = collect(range(2e4, 1e5, length = 8))
        dp = fill(1e4, 8)
        t = 300 .* (p ./ 1e5) .^ 0.2857 .- 3.0   # unstable throughout, and a hot surface layer
        t[end] += 8
        e0 = sum(t .* dp)
        adjust!(t, p, dp)
        th = t .* (1e5 ./ p) .^ (287.04 / 1004.64)
        @test all(diff(th) .<= 1e-6)
        @test isapprox(sum(t .* dp), e0, rtol = 1e-12)
    end

    @testset "a column: drag slows the wind, the surface warms cold air, radiation relaxes" begin
        nl = 10
        sig = collect(range(0.05, 0.95, length = nl))
        dsig = fill(0.1, nl)
        v = zeros(nl, 3); v[:, 1] .= 10.0
        t = 220 .+ 60 .* sig
        q = fill(1e-4, nl)
        tref = t .+ 1
        t0 = copy(t)
        step_column!(v, t, q, 1e5, sig, dsig, 290.0, 0.0, tref, 3600.0, Params())
        @test v[1, 1] == 10.0           # no drag above the boundary layer
        @test v[nl, 1] < 10.0
        @test t[nl] > t0[nl]            # a warmer surface heats the lowest layer
        @test q[nl] > 1e-4              # and moistens it over the sea
        @test t[1] > t0[1]              # relaxation toward tref
    end

    # the Fortran core and the Julia physics together, on a synthetic state
    @testset "coupled: core + physics stay finite and dry air stays dry" begin
        if !isfile(lib)
            @info "skipped: build the core library first ($lib)"
        else
            n, nl = 12, 10
            sh = collect(range(0.0, 1.0, length = nl + 1))
            ccall((:monsoon_init, lib), Cvoid, (Cint, Cint, Ptr{Float64}, Float64), n, nl, sh, 4e15)
            lat = zeros(n, n, 6); lon = zeros(n, n, 6); area = zeros(n, n, 6)
            ccall((:monsoon_grid, lib), Cvoid, (Ptr{Float64}, Ptr{Float64}, Ptr{Float64}), lat, lon, area)
            @test isapprox(sum(area), 4pi * 6.371229e6^2, rtol = 5e-3)  # midpoint-rule cell areas at C12
            sig = 0.5 .* (sh[1:end-1] .+ sh[2:end])
            # a solid-body zonal wind of 10 m/s at the equator, a standard lapse-rate column
            ux = zeros(n, n, 6, nl); uy = zeros(n, n, 6, nl); uz = zeros(n, n, 6, nl)
            t = zeros(n, n, 6, nl); q = zeros(n, n, 6, nl)
            for k in 1:nl, f in 1:6, j in 1:n, i in 1:n
                ux[i, j, f, k] = -10 * cos(lat[i, j, f]) * sin(lon[i, j, f])
                uy[i, j, f, k] = 10 * cos(lat[i, j, f]) * cos(lon[i, j, f])
                t[i, j, f, k] = max(288 * sig[k]^0.19, 210)
            end
            ps = fill(1e5, n, n, 6); zs = zeros(n, n, 6)
            ccall((:monsoon_set_state, lib), Cvoid, (Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}), ux, uy, uz, t, q, ps, zs)
            precip = zeros(n, n, 6)
            for _ in 1:8
                ccall((:monsoon_run, lib), Cvoid, (Float64, Cint), 600.0, 3)
                ccall((:monsoon_get_state, lib), Cvoid, (Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}), ux, uy, uz, t, q, ps)
                Physics.step!(ux, uy, uz, t, q, ps, sig, diff(sh), fill(250.0, n, n, 6), zeros(n, n, 6), t, 1800.0, Params(), precip)
                ccall((:monsoon_set_state, lib), Cvoid, (Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}), ux, uy, uz, t, q, ps, zs)
            end
            @test all(isfinite, t) && all(isfinite, ux) && all(isfinite, ps)
            @test 9e4 < minimum(ps) && maximum(ps) < 1.1e5
            @test maximum(abs, ux) < 30
            @test sum(precip) >= 0
        end
    end
end
