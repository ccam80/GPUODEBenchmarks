# Write generated/fabbri_settled.toml, the state the fabbri_step and fabbri_step_final problems start from: the Fabbri-Linder model beating without ACh or Iso for SETTLE_S seconds, taken at its last maximum diastolic potential.
#   julia --project=. runner_scripts/fabbri_settle.jl

using OrdinaryDiffEqAdamsBashforthMoulton
using SciMLBase: ODEProblem, ContinuousCallback, solve, u_modified!, successful_retcode
using TOML

include(joinpath(@__DIR__, "generated", "fabbri_linder_rhs.jl"))

const SETTLE_S = 200.0
const TOLERANCE = 1.0e-12
# The voltage in mV that a minimum must lie below to end a beat.
const DIASTOLE_MV = -50.0
const SETTLED_PATH = joinpath(@__DIR__, "generated", "fabbri_settled.toml")

rhs!(du, u, p, t) = fabbri_linder_rhs!(du, u, 0.0, 0.0, t)

"Return the (time, state) of every maximum diastolic potential of the unstimulated model over `span` seconds."
function diastolic_states(span)
    du = similar(FABBRI_LINDER_Y0)
    found = Tuple{Float64, Vector{Float64}}[]
    slope(u, t, integrator) = (rhs!(du, u, nothing, t); du[1])
    function keep!(integrator)
        integrator.u[1] < DIASTOLE_MV && push!(found, (integrator.t, copy(integrator.u)))
        u_modified!(integrator, false)
    end
    callback = ContinuousCallback(slope, keep!, nothing; save_positions = (false, false))
    solution = solve(ODEProblem(rhs!, copy(FABBRI_LINDER_Y0), (0.0, span)), VCABM(); abstol = TOLERANCE,
        reltol = TOLERANCE, save_everystep = false, maxiters = 10^9, callback)
    successful_retcode(solution) || error("the settling solve ended with $(solution.retcode)")
    return found
end

function main()
    beats = diastolic_states(SETTLE_S)
    intervals = 1000 .* diff(first.(beats))
    t, state = beats[end]
    println("beats: ", length(beats), ", first intervals (ms): ", intervals[1:3], ", last: ", intervals[(end - 2):end])
    open(SETTLED_PATH, "w") do io
        TOML.print(io, Dict("states" => FABBRI_LINDER_STATES, "settled" => state, "time_s" => t,
            "interval_ms" => intervals[end]); sorted = true)
    end
end

main()
