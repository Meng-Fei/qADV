"""
Vanilla Grover sampler: estimates the marked count by quantum counting, sets
the iteration count `k*` from the estimate, and draws Grover samples at `k*`
iterations. The retry-until-marked chain is run by `run_chain_VanillaGrover!`
in `scripts/chain_runners.jl`.

Oracle cost (1 oracle = 1 E(z) query):
- each attempt costs `k_star + 1` (k* phase-oracle calls + 1 query of the
  measured state);
- the counting cost (bootstrap + main attempt) is paid once at chain start
  and recorded in `sampler.counting_oracle`.
"""

using Random


# =============================================================================
# VanillaGroverSampler
# =============================================================================

"""
    VanillaGroverSampler

# Noiseless / noisy backends
- `channel == nothing` (default): closed-form analytic Grover via
  `GroverAnalytic + sample_grover`, O(1) per sample.
- `channel::PauliNoiseChannel`: state-vector MCWF via `GroverEvolution +
  noisy_grover_search`, O(2^n) per sample. Noise is applied after state
  preparation and after every Grover iteration.

Oracle accounting is identical in both branches (k* + 1 per attempt,
retry-until-marked semantics) — noise only changes the measurement outcome
distribution, not the algorithm's logical query count.

# Fields
- `n_qubits::Int`
- `solution_set::Vector{Int}`: 0-indexed marked states (E ≤ threshold)
- `g::GroverAnalytic`: analytic Grover model (closed-form probabilities)
- `k_star::Int`: iteration count derived from the counted estimate M̂
- `oracle_cost_per_sample::Int`: `k_star + 1` per attempt
- `Ez_ref::Vector{Float64}`: reference to the energy landscape
- `channel::Union{Nothing, PauliNoiseChannel}`: nothing = noiseless closed-form;
  PauliNoiseChannel = state-vector MCWF (per-Q-iter + 1 prep noise injection)
- `ge::Union{Nothing, GroverEvolution}`: state-vector backend, built only when
  channel != nothing
- `rng::AbstractRNG`
"""
mutable struct VanillaGroverSampler
    n_qubits::Int
    solution_set::Vector{Int}
    g::GroverAnalytic
    k_star::Int
    oracle_cost_per_sample::Int
    counting_oracle::Int            # two-stage PE-counting cost (bootstrap + adaptive), paid once at chain start
    Ez_ref::Vector{Float64}
    channel::Union{Nothing, PauliNoiseChannel}
    ge::Union{Nothing, GroverEvolution}
    rng::AbstractRNG
end

"""
    VanillaGroverSampler(n_qubits, Ez; threshold=0.0, seed=42)

Construct a vanilla Grover sampler. Marked states: `Ez[i] <= threshold` (1-indexed i).

The marked count `M` is **always** estimated by two-stage QPE counting: bootstrap at the Gao default
register size, then adaptive `p* = ⌈log₂((π²/2)·√(N/M̂_boot))⌉` for the
main attempt. The Grover iteration count `k*` is derived from the
counted estimate `M̂`, never from the ground-truth `M`. The combined counting
oracle cost (bootstrap + adaptive) is recorded in `counting_oracle` for
oracle-honest accounting.
"""
function VanillaGroverSampler(
    n_qubits::Integer,
    Ez::Vector{Float64};
    threshold::Float64 = 0.0,
    seed::Integer = 42,
    channel::Union{Nothing, PauliNoiseChannel} = nothing,
)
    N = 1 << n_qubits
    length(Ez) == N || throw(DimensionMismatch(
        "Ez length $(length(Ez)) != 2^$n_qubits = $N"))
    if channel !== nothing
        channel.n_qubits == Int(n_qubits) || throw(DimensionMismatch(
            "channel.n_qubits $(channel.n_qubits) != n_qubits $n_qubits"))
    end

    rng = MersenneTwister(seed)
    g = GroverAnalytic_with_counting(
        Int(n_qubits), Ez;
        E0 = threshold,
        rng = rng,
    )

    # k* derived from the QPE-counted M̂ (g.k_opt is computed inside
    # GroverAnalytic_with_counting from M̂, not from the true M).
    k_star = max(1, g.k_opt)

    marked = findall(e -> e <= threshold, Ez) .- 1  # 0-indexed
    # State-vector backend only when noisy; built once per sampler.
    ge = channel === nothing ?
        nothing :
        GroverEvolution(Int(n_qubits), Ez; E0 = threshold)
    # oracle_cost_per_sample = k_star + 1: k* phase oracles in iterations
    # plus 1 oracle for the post-measurement marked-check Ez[z+1] <= threshold
    # (1 oracle = 1 E(z) query).
    VanillaGroverSampler(
        Int(n_qubits), marked, g, k_star, k_star + 1,
        g.counting_oracle_charge,
        Ez, channel, ge, rng,
    )
end
