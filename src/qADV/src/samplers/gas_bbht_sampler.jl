"""
GAS-BBHT sampler — Dürr-Høyer (1996) adaptive Grover minimization with
Boyer-Brassard-Høyer-Tapp (1998) randomized iteration scheduling.

Each round (`step_gas!` / `noisy_step_gas!`):
  1. Draw `k` uniformly from `{0, …, m − 1}` via the BBHT schedule.
  2. Run Grover with marker `O_f(x) = [E_z(x) < τ]`, measure → `z_out`.
  3. If `E_z(z_out) < τ`: lower threshold, reset `m ← 1`.
     Else: grow `m ← min(⌈λ · m⌉, ⌈√(2^n)⌉)`.

# Attack-enumeration mode (default)
By default this sampler sets `threshold_floor = 0.0` on the underlying
`GroverAdaptiveSearch`, so `current_threshold` clamps at the attack threshold
(E = 0 is the misclassification boundary). Once τ reaches 0, the marked set
freezes at `{z : E(z) < 0}` (the attack-success set) and subsequent rounds
enumerate that fixed set rather than chase argmin. Pass
`threshold_floor = nothing` to recover Dürr-Høyer minimum finding. With
`E_init = 0.0` and `threshold_floor = 0.0` the marked set is fixed from the
first round (fixed-threshold BBHT).

Oracle cost per round = k_used + 1 (k_used phase-oracle calls + 1 query of
E(z_out)).
"""

using Random


# =============================================================================
# GASBBHTSampler
# =============================================================================

"""
    GASBBHTSampler

# Fields
- `n_qubits::Int`
- `Ez::Vector{Float64}`: energy landscape (reference, not copied)
- `gas::GroverAdaptiveSearch`: the wrapped GAS instance (mutated each round)
- `channel::Union{Nothing, PauliNoiseChannel}`: nothing = noiseless analytic
  (closed-form Grover); PauliNoiseChannel = state-vector MCWF with noise after
  state preparation and after every Grover iteration. Oracle accounting is the
  same in both branches.
"""
mutable struct GASBBHTSampler
    n_qubits::Int
    Ez::Vector{Float64}
    gas::GroverAdaptiveSearch
    channel::Union{Nothing, PauliNoiseChannel}
end

"""
    GASBBHTSampler(n_qubits, Ez; E_init=nothing, threshold_floor=0.0, lambda=6/5, seed=42)

Construct a GAS sampler. `E_init = nothing` uses the Dürr-Høyer protocol
(a random state's energy is the initial threshold). Noiseless sampling uses
the analytic GroverAnalytic closed form.

`threshold_floor` defaults to `0.0` (attack enumeration: τ clamps at the
misclassification boundary; the marked set freezes at the attack-success set
once τ reaches the floor). Pass `threshold_floor = nothing` for Dürr-Høyer
minimum finding (τ shrinks to min(Ez)).
"""
function GASBBHTSampler(
    n_qubits::Integer,
    Ez::Vector{Float64};
    E_init::Union{Float64, Nothing} = nothing,
    threshold_floor::Union{Float64, Nothing} = 0.0,
    lambda::Float64 = 6 / 5,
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

    schedule = BBHTSchedule(lambda = lambda, m_max = ceil(Int, sqrt(N)))
    gas = GroverAdaptiveSearch(
        Int(n_qubits), Ez;
        E_init = E_init,
        threshold_floor = threshold_floor,
        schedule = schedule,
        rng = MersenneTwister(seed)
    )
    GASBBHTSampler(Int(n_qubits), Ez, gas, channel)
end
