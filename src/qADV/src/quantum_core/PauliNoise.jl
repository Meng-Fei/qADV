# PauliNoise.jl
# Anisotropic single-qubit Pauli error channel under Monte Carlo Wave Function
# (MCWF) unraveling, injected between Grover iterations.
#
# Physical basis
#   Gottesman 1997 / Wallman-Emerson 2016: any Markovian local gate error is
#   equivalent under Pauli twirling to a Pauli channel. A 3-rate anisotropic
#   (p_X, p_Y, p_Z) therefore covers the worst-case for depolarizing,
#   dephasing, coherent-over-rotation, and (approximately) amplitude damping.
#
# References
#   Mølmer, Castin, Dalibard, JOSA B 10, 524 (1993) — MCWF method
#   Pablo-Norman, Ruiz-Altaba, PRA 61, 012301 (1999) — Grover-under-noise
#
# API entry points
#   PauliNoiseChannel(n_qubits, p_x, p_y, p_z; seed)
#   pauli_noise_symmetric(n_qubits, p_total; seed)
#   apply_noise!(state, channel)
#   noisy_grover_search(ge, channel; iterations)
#   noisy_step_gas!(gas, channel)

using Random: AbstractRNG, MersenneTwister, default_rng, rand

#==============================================================================#
# PauliNoiseChannel
#==============================================================================#

"""
    PauliNoiseChannel(n_qubits, p_x, p_y, p_z; seed=nothing)

Anisotropic single-qubit Pauli error channel. Between evolution steps, each
qubit independently draws one of `{I, X, Y, Z}` with probabilities
`(1-p_x-p_y-p_z, p_x, p_y, p_z)` and that Pauli is applied to the state vector
(MCWF single-trajectory semantics).

# Fields
- `n_qubits::Int`
- `p_x::Float64`, `p_y::Float64`, `p_z::Float64` — per-qubit per-step error rates
- `p_eq::Float64` — cached `p_x + p_y + p_z` (total error rate; 0 < p_eq ≤ 3/4)
- `rng::AbstractRNG` — MersenneTwister(seed) if seed given, else `default_rng()`

# Physical interpretation
`p_eq` is the total per-qubit per-step error rate. Symmetric depolarizing
(used in the paper): `p_x = p_y = p_z = p_eq/3`.

# Constraints
- each `p_α ≥ 0`
- `p_eq ≤ 0.75` (physical positivity; at `p_eq = 0.75` channel is fully mixing).
  Values above 0.5 are flagged with a `@warn`.

# Example
```julia
# Symmetric depolarizing, total p_eq = 1e-3
ch = PauliNoiseChannel(20, 1e-3/3, 1e-3/3, 1e-3/3; seed=42)
apply_noise!(state, ch)
```
"""
struct PauliNoiseChannel
    n_qubits::Int
    p_x::Float64
    p_y::Float64
    p_z::Float64
    p_eq::Float64
    rng::AbstractRNG
end

function PauliNoiseChannel(
    n_qubits::Integer,
    p_x::Real,
    p_y::Real,
    p_z::Real;
    seed::Union{Integer, Nothing} = nothing,
)
    n_qubits >= 1 || throw(ArgumentError("n_qubits must be >= 1, got $n_qubits"))
    px, py, pz = Float64(p_x), Float64(p_y), Float64(p_z)
    (px >= 0 && py >= 0 && pz >= 0) || throw(ArgumentError(
        "each Pauli rate must be ≥ 0; got ($px, $py, $pz)"))
    p_eq = px + py + pz
    # Hard bound: p_eq ≤ 1.0 (CPTP requirement; at exactly 1.0 the identity branch
    # vanishes — every step is a Pauli gate).
    p_eq <= 1.0 + 1e-12 || throw(ArgumentError(
        "p_eq = p_x + p_y + p_z must be ≤ 1.0 (CPTP limit); got $p_eq"))
    if p_eq >= 0.75
        @warn ("PauliNoiseChannel with p_eq = $p_eq ≥ 0.75 — fully-mixed fixed " *
               "point reached; result will be close to maximally mixed state.") maxlog=3
    elseif p_eq >= 0.5
        @warn "PauliNoiseChannel with p_eq = $p_eq ≥ 0.5 — state is rapidly randomized" maxlog=3
    end
    rng = seed === nothing ? default_rng() : MersenneTwister(Int(seed))
    PauliNoiseChannel(Int(n_qubits), px, py, pz, p_eq, rng)
end

"""
    pauli_noise_symmetric(n_qubits, p_total; seed=nothing) -> PauliNoiseChannel

Symmetric depolarizing: `p_x = p_y = p_z = p_total / 3`.
"""
pauli_noise_symmetric(n_qubits::Integer, p_total::Real; seed=nothing) =
    PauliNoiseChannel(n_qubits, p_total/3, p_total/3, p_total/3; seed=seed)

#==============================================================================#
# CPU apply_noise! — core MCWF single-trajectory step
#==============================================================================#

"""
    apply_noise!(state, channel::PauliNoiseChannel) -> state

Apply one realization of the anisotropic Pauli channel to `state`, in-place.

For each qubit `i`, sample `e_i ∈ {I, X, Y, Z}` with probabilities
`(1-p_eq, p_x, p_y, p_z)` (where `p_eq = p_x + p_y + p_z`); apply
`σ_{e_i}^{(i)}` to the state vector.

# Zero-noise fast path
If `channel.p_eq == 0.0` the function returns immediately — no rng call, no
allocation, no work.

# Operator actions
- `X_i`: swap amplitudes `state[j] <-> state[j ⊕ (1<<(i-1))]` (pairwise).
- `Z_i`: multiply `state[j] *= -1` where bit `i-1` of `j-1` is 1.
- `Y_i ≡ iXZ_i`: apply Z then X. Global phase `i` is dropped (an MCWF single
  trajectory is only defined up to a global phase).

# Complexity
O(N) per erring qubit. Expected erring qubits per call: `n · p_eq`.
"""
function apply_noise!(state::AbstractVector{T}, channel::PauliNoiseChannel) where {T <: Complex}
    # Zero-noise fast path
    channel.p_eq == 0.0 && return state

    n = channel.n_qubits
    N = length(state)
    N == 1 << n || throw(DimensionMismatch(
        "state length $N != 2^$n = $(1 << n)"))

    p_x, p_y, p_z = channel.p_x, channel.p_y, channel.p_z
    rng = channel.rng

    @inbounds for i in 0:n-1
        u = rand(rng)
        # Decision tree: I, X, Y, Z
        if u < p_x
            _apply_x!(state, i, N)
        elseif u < p_x + p_y
            _apply_y!(state, i, N)
        elseif u < p_x + p_y + p_z
            _apply_z!(state, i, N)
        end
        # else: identity (no-op)
    end
    state
end

"""Swap amplitudes across bit-i in-place (X_i on qubit i)."""
@inline function _apply_x!(state::AbstractVector{<:Complex}, i::Int, N::Int)
    bit = 1 << i
    # Enumerate all pairs (j, j ⊕ bit) with j < j ⊕ bit
    # Iterate over blocks of size 2*bit; within each, swap the lower and upper half
    block = 2 * bit
    @inbounds for base in 0:block:N-1
        @simd for off in 0:bit-1
            a = base + off + 1          # 1-indexed low partner
            b = a + bit                 # 1-indexed high partner (bit flipped)
            state[a], state[b] = state[b], state[a]
        end
    end
    nothing
end

"""Multiply amplitudes where bit-i is 1 (Z_i on qubit i)."""
@inline function _apply_z!(state::AbstractVector{T}, i::Int, N::Int) where {T <: Complex}
    bit = 1 << i
    block = 2 * bit
    @inbounds for base in 0:block:N-1
        @simd for off in bit:block-1
            state[base + off + 1] = -state[base + off + 1]
        end
    end
    nothing
end

"""
Apply Y_i = iX_iZ_i to state. Global phase i is dropped.

Order: Y_i |0⟩ = +i |1⟩ (sign on high), Y_i |1⟩ = -i |0⟩ (sign on low).
Dropping the ±i global phase, the operation is:
    a_low'  = -a_high
    a_high' = +a_low
This is X followed by Z applied to the low partner — but easier to write it
as one paired rewrite.
"""
@inline function _apply_y!(state::AbstractVector{T}, i::Int, N::Int) where {T <: Complex}
    bit = 1 << i
    block = 2 * bit
    @inbounds for base in 0:block:N-1
        @simd for off in 0:bit-1
            a = base + off + 1
            b = a + bit
            # Y|0⟩ = i|1⟩, Y|1⟩ = -i|0⟩. Dropping the ±i global phase,
            # effective action is:  (s_a, s_b) → (-s_b, s_a).
            s_a = state[a]
            s_b = state[b]
            state[a] = -s_b
            state[b] = s_a
        end
    end
    nothing
end
#==============================================================================#
# noisy_grover_search — iteration-by-iteration noise injection
#==============================================================================#

"""
    noisy_grover_search(ge::GroverEvolution, channel::PauliNoiseChannel;
                        iterations::Int, noisy_prep::Bool=true) -> Vector{ComplexF64}

Initialize to uniform superposition `|s⟩`, run `iterations` Grover iterations
with one Pauli channel realization after each iteration.

# State-preparation noise
If `noisy_prep == true` (default), one `apply_noise!` call is injected
immediately after preparation of `|s⟩` to model the cumulative Pauli-twirled
error of the Hadamard-layer prep circuit (one Grover iteration's worth of
error). Set `noisy_prep=false` for iteration-only noise.

At `channel.p_eq == 0` this is bit-exact equivalent to `grover_search(ge;
iterations)` (single C call, no noise overhead).
"""
function noisy_grover_search(
    ge::GroverEvolution,
    channel::PauliNoiseChannel;
    iterations::Int,
    noisy_prep::Bool = true,
)::Vector{ComplexF64}
    iterations >= 0 || throw(ArgumentError("iterations must be ≥ 0"))
    # Fast path: ideal
    if channel.p_eq == 0.0
        return grover_search(ge; iterations=iterations)
    end
    # Noisy path: step by step
    state = grover_search(ge; iterations=0)  # initialize to |s⟩
    if noisy_prep
        apply_noise!(state, channel)         # prep noise: 1 Q-iter equivalent
    end
    @inbounds for _ in 1:iterations
        grover_iterate!(state, ge; iterations=1)
        apply_noise!(state, channel)
    end
    state
end

#==============================================================================#
# noisy_step_gas! — thin wrapper that injects channel into GAS inner Grover
#==============================================================================#

"""
    noisy_step_gas!(gas::GroverAdaptiveSearch, channel::PauliNoiseChannel) -> NamedTuple

Execute one GAS BBHT round with a noisy Grover sample: the inner Grover
`k_used` iterations are run with `apply_noise!` between iterations (so the
BBHT schedule sees the noisy success probability, not the ideal one).

At `channel.p_eq == 0.0` this is bit-exact to `step_gas!(gas)` (the ideal
Grover is re-used unmodified in that case). For non-zero `p_eq`, this
function builds its own state-vector `GroverEvolution` internally, so it
works regardless of how the underlying GAS struct is configured (the GAS
struct itself only owns the analytic sampling backend).
"""
function noisy_step_gas!(gas::GroverAdaptiveSearch, channel::PauliNoiseChannel)
    if channel.p_eq == 0.0
        return step_gas!(gas)
    end

    m = gas.schedule.m_current
    j = rand(gas.rng, 0:m-1)

    marked_indices = findall(e -> e < gas.current_threshold, gas.Ez) .- 1
    if isempty(marked_indices)
        round_idx = length(gas.trajectory) + 1
        entry = (round=round_idx, threshold=gas.current_threshold,
                 k_used=0, z_out=gas.best_z, improved=false,
                 cumulative_queries=gas.cumulative_queries)
        push!(gas.trajectory, entry)
        return (improved=false, z_out=gas.best_z, exhausted=true)
    end

    # Noisy Grover sample
    ge = GroverEvolution(gas.n_qubits, gas.Ez; E0=gas.current_threshold)
    state = noisy_grover_search(ge, channel; iterations=j)
    z_candidate = sample(state, 1; rng=gas.rng)[1]

    # Same measurement-aware accounting as step_gas!: j Grover iterations +
    # 1 marked-check.
    gas.cumulative_queries += j + 1

    candidate_energy = gas.Ez[z_candidate + 1]
    improved = candidate_energy < gas.current_threshold
    if improved
        # Apply optional threshold floor (attack-enumeration mode), same as step_gas!.
        new_threshold = candidate_energy
        if gas.threshold_floor !== nothing && new_threshold < gas.threshold_floor
            new_threshold = gas.threshold_floor
        end
        gas.current_threshold = new_threshold
        gas.best_z = z_candidate
        gas.best_energy = candidate_energy
        reset!(gas.schedule)
    else
        next_m!(gas.schedule)
    end

    round_idx = length(gas.trajectory) + 1
    entry = (round=round_idx, threshold=gas.current_threshold,
             k_used=j, z_out=z_candidate, improved=improved,
             cumulative_queries=gas.cumulative_queries)
    push!(gas.trajectory, entry)

    (improved=improved, z_out=z_candidate, exhausted=false)
end
