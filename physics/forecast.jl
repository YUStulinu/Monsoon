#=
The forecast driver: the Fortran dynamical core (libmonsoon, through ccall)
and the Julia physics, process-split.

  julia -t 8 physics/forecast.jl grid  [--n 48]                    writes run/grid_C48.bin
  julia -t 8 physics/forecast.jl run --init run/init/X.bin --out run/fc/X.bin [--days 10] [--dt 300] [--no-physics]

Files are little-endian, column-major. The forecast output is Float32
[lon 240, lat 121, field 3, lead] with fields Z500 (m2/s2), T850 (K),
precipitation over the preceding 12 hours (mm), leads 0, 12, ..., 24 days h.
=#
include(joinpath(@__DIR__, "Physics.jl"))
using .Physics

const LIB = joinpath(@__DIR__, "..", "dycore", "build", Sys.iswindows() ? "libmonsoon.dll" : "libmonsoon.so")
const NLEV = 20
const SIGMA_HALF = collect(range(0.0, 1.0, length = NLEV + 1))
const NU4 = parse(Float64, get(ENV, "MONSOON_NU4", "4.0e15"))

function args()
    d = Dict{String,String}()
    a = ARGS[2:end]
    i = 1
    while i <= length(a)
        k = replace(a[i], "--" => "")
        if i < length(a) && !startswith(a[i+1], "--")
            d[k] = a[i+1]; i += 2
        else
            d[k] = ""; i += 1
        end
    end
    d
end

init_core(n) = ccall((:monsoon_init, LIB), Cvoid, (Cint, Cint, Ptr{Float64}, Float64), n, NLEV, SIGMA_HALF, NU4)

function grid(n)
    lat = zeros(n, n, 6); lon = zeros(n, n, 6); area = zeros(n, n, 6)
    ccall((:monsoon_grid, LIB), Cvoid, (Ptr{Float64}, Ptr{Float64}, Ptr{Float64}), lat, lon, area)
    lat, lon, area
end

function write_grid(n, path)
    init_core(n)
    lat, lon, area = grid(n)
    open(path, "w") do io
        write(io, Int32(n), Int32(NLEV))
        write(io, SIGMA_HALF)
        write(io, lat, lon, area)
    end
end

function read_init(path)
    open(path) do io
        n = Int(read(io, Int32)); nl = Int(read(io, Int32))
        @assert nl == NLEV
        r4() = (a = Array{Float64}(undef, n, n, 6, nl); read!(io, a); a)
        r3() = (a = Array{Float64}(undef, n, n, 6); read!(io, a); a)
        ux, uy, uz, t, q = r4(), r4(), r4(), r4(), r4()
        ps, zs, ts, land = r3(), r3(), r3(), r3()
        tref = r4()
        (; n, ux, uy, uz, t, q, ps, zs, ts, land, tref)
    end
end

function outputs!(out, lead, n, plat, plon, precip)
    z = zeros(n, n, 6); t = zeros(n, n, 6)
    ccall((:monsoon_on_pressure, LIB), Cvoid, (Float64, Ptr{Float64}, Ptr{Float64}), 50000.0, z, t)
    tmp = zeros(n, n, 6)
    ccall((:monsoon_on_pressure, LIB), Cvoid, (Float64, Ptr{Float64}, Ptr{Float64}), 85000.0, tmp, t)
    np = length(plat)
    for (c, f) in enumerate((z, t, precip))
        r = zeros(np)
        ccall((:monsoon_remap, LIB), Cvoid, (Ptr{Float64}, Cint, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}), f, np, plat, plon, r)
        out[:, :, c, lead] .= reshape(Float32.(r), 240, 121)
    end
end

function run(a)
    s = read_init(a["init"])
    n = s.n
    days = parse(Int, get(a, "days", "10"))
    dt = parse(Float64, get(a, "dt", "300"))
    physics = !haskey(a, "no-physics")
    phys_every = 6                          # physics every 30 minutes
    init_core(n)
    ccall((:monsoon_set_state, LIB), Cvoid, (Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}),
          s.ux, s.uy, s.uz, s.t, s.q, s.ps, s.zs)
    # the WeatherBench2 1.5-degree grid, lon fastest
    plat = [deg2rad(-90 + 1.5 * j) for i in 0:239, j in 0:120][:]
    plon = [deg2rad(1.5 * i) for i in 0:239, j in 0:120][:]
    nlead = 2 * days + 1
    out = zeros(Float32, 240, 121, 3, nlead)
    precip = zeros(n, n, 6)
    outputs!(out, 1, n, plat, plon, precip)
    sigma = 0.5 .* (SIGMA_HALF[1:end-1] .+ SIGMA_HALF[2:end])
    dsig = diff(SIGMA_HALF)
    pr = Params()
    ux, uy, uz, t, q, ps = similar(s.ux), similar(s.ux), similar(s.ux), similar(s.ux), similar(s.ux), similar(s.ps)
    steps_12h = round(Int, 12 * 3600 / dt)
    @assert steps_12h % phys_every == 0
    t0 = time()
    for lead in 2:nlead
        precip .= 0
        for _ in 1:(steps_12h ÷ phys_every)
            ccall((:monsoon_run, LIB), Cvoid, (Float64, Cint), dt, phys_every)
            if physics
                ccall((:monsoon_get_state, LIB), Cvoid, (Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}),
                      ux, uy, uz, t, q, ps)
                Physics.step!(ux, uy, uz, t, q, ps, sigma, dsig, s.ts, s.land, s.tref, dt * phys_every, pr, precip)
                ccall((:monsoon_set_state, LIB), Cvoid, (Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}),
                      ux, uy, uz, t, q, ps, s.zs)
            end
        end
        outputs!(out, lead, n, plat, plon, precip)
        any(isnan, out[:, :, 1, lead]) && error("the forecast blew up at lead $(12 * (lead - 1)) h")
    end
    mkpath(dirname(a["out"]))
    open(io -> write(io, out), a["out"], "w")
    println("$(basename(a["out"])): $(days) days in $(round(time() - t0, digits = 1)) s, physics = $physics")
end

if length(ARGS) >= 1 && ARGS[1] == "grid"
    a = args()
    n = parse(Int, get(a, "n", "48"))
    mkpath(joinpath(@__DIR__, "..", "run"))
    write_grid(n, joinpath(@__DIR__, "..", "run", "grid_C$n.bin"))
elseif length(ARGS) >= 1 && ARGS[1] == "run"
    run(args())
end
