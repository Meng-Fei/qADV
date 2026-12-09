# Measurement.jl — Born-rule sampler. `noisy_grover_search` and
# `noisy_step_gas!` measure their output state vectors via this routine.

using Random: default_rng
using StatsBase: sample as statsbase_sample, Weights

"""
    sample(state::AbstractVector{<:Complex}, n::Int; rng=default_rng()) -> Vector{Int}

Sample `n` measurement outcomes from a complex state vector by drawing from
the Born distribution `|amplitude|^2`. Returns 0-indexed basis-state labels.
"""
function sample(state::AbstractVector{<:Complex}, n::Int; rng=default_rng())
    probs = abs2.(state)
    statsbase_sample(rng, 0:length(probs)-1, Weights(probs), n)
end
