# QuantumCounting.jl
# Phase-Estimation-on-Grover-operator quantum counting (Brassard, Høyer, Mosca,
# Tapp 2002; Gao, Hayes, Croke, Messenger, Veitch *Phys. Rev. Research* 4, 023006
# (2022), §II.D).
#
# Goal: estimate the marked fraction `a = M / N` from a phase-estimation
# circuit on the Grover operator Q. Output `M̂ = round(N · sin²(θ̂))`, with
# oracle cost `2^p − 1` per call. The counting-register outcome is sampled from
# its closed-form distribution P(b|θ).
#
# Cost convention:
#   1 PE counting attempt = sum_{j=0}^{p-1} 2^j = 2^p − 1 oracle calls.
#   Single attempt (Gao 2022 default), success ≥ 8/π² ≈ 81%.
#
# References
#   Gao, Hayes, Croke, Messenger, Veitch, Phys. Rev. Research 4, 023006 (2022)
#   Brassard, Høyer, Mosca, Tapp, AMS Contemp. Math. 305, 53-74 (2002)
#   Cleve, Ekert, Macchiavello, Mosca, Proc. R. Soc. A 454, 339 (1998)

using Random: AbstractRNG, default_rng, rand

#==============================================================================#
# QuantumCountingPE struct
#==============================================================================#

"""
    QuantumCountingPE

Configuration for one quantum counting subroutine call.

# Fields
- `p::Int`: counting register size; cost = `2^p − 1` oracle calls per attempt.
- `n_states::Int`: size of the search space, N = 2^n. Drives M̂ reconstruction.
"""
struct QuantumCountingPE
    p::Int
    n_states::Int
    function QuantumCountingPE(p::Int, n_states::Int)
        p >= 1 || throw(ArgumentError("p must be ≥ 1, got $p"))
        n_states >= 1 || throw(ArgumentError("n_states must be ≥ 1, got $n_states"))
        new(p, n_states)
    end
end

"""
    counting_oracle_cost(qc::QuantumCountingPE) -> Int

Total oracle calls per `quantum_counting_attempt` call: `2^p − 1`.
"""
counting_oracle_cost(qc::QuantumCountingPE)::Int = (1 << qc.p) - 1

"""
    gao_default_p(n_states::Int) -> Int

Bootstrap counting-register size from Gao 2022:
`p_init = ⌈(1/2) log₂ n_states⌉`. Used once per landscape to estimate `M̂`
before deriving an adaptive `p*` (see `adaptive_counting_p`).
"""
function gao_default_p(n_states::Int)::Int
    n_states >= 2 || return 2
    max(2, ceil(Int, 0.5 * log2(n_states)))
end

"""
    adaptive_counting_p(n_states::Int, M_estimate::Int; safety_factor=π^2/2) -> Int

Adaptive p* given a bootstrap M̂. Targets cost `(π²/2)·√(n_states/M̂)` per
attempt — same scaling as a single Grover shot `(π/4)·√(n_states/M̂)`.

Formula: `p* = ⌈log₂((π²/2)·√(n_states / max(M̂, 1)))⌉`,
clamped to `[2, ⌈log₂ n_states⌉ + 2]`.
"""
function adaptive_counting_p(n_states::Int, M_estimate::Int;
                              safety_factor::Float64 = π^2 / 2)::Int
    M_eff = max(M_estimate, 1)
    arg = safety_factor * sqrt(n_states / M_eff)
    p_star = ceil(Int, log2(max(arg, 2.0)))
    # Cap to avoid p > log2(n_states) + 2 (no precision gain past that)
    p_max = max(2, ceil(Int, log2(max(n_states, 2))) + 2)
    clamp(p_star, 2, p_max)
end

#==============================================================================#
# Closed-form PE outcome distribution P(b | θ)
#==============================================================================#

"""
    pe_pmf(theta::Float64, p::Int) -> Vector{Float64}

Closed-form PMF for the counting-register outcome b ∈ {0, …, 2^p − 1} after
phase estimation on Grover operator Q with eigenvalues `e^{±2iθ}` from initial
state `|s⟩ = (|s₊⟩ + |s₋⟩)/√2`. Each branch contributes a Dirichlet kernel
(sinc²-like) peaking near `b ≈ 2^p · θ/π` and `b ≈ 2^p · (π − θ)/π`:

    P(b | θ) = (1/2) · [D(b; θ, p) + D(b; π − θ, p)]
    D(b; φ, p) = (sin(2^p · (φ − π b / 2^p)) / sin(φ − π b / 2^p) / 2^p)²

This is the counting-register marginal of the controlled-Q chain followed by
the inverse QFT and measurement.

When φ − πb/2^p ≈ 0 the kernel is evaluated at its limit D = 1
(lim sin(N x)/sin(x) = N), avoiding 0/0.
"""
function pe_pmf(theta::Float64, p::Int)::Vector{Float64}
    p >= 1 || throw(ArgumentError("p must be ≥ 1, got $p"))
    isfinite(theta) || throw(ArgumentError("theta must be finite, got $theta"))

    Np = 1 << p
    Np_f = Float64(Np)
    pmf = Vector{Float64}(undef, Np)

    @inbounds for b in 0:(Np - 1)
        # branch +: phase φ_+ = θ
        # branch −: phase φ_− = π − θ
        # D(b; φ, p) = |sin(Np·(φ - πb/Np)) / (Np · sin(φ - πb/Np))|²
        x_plus  = theta            - π * b / Np_f
        x_minus = (π - theta)      - π * b / Np_f
        d_plus  = _dirichlet_sq(Np_f, x_plus)
        d_minus = _dirichlet_sq(Np_f, x_minus)
        pmf[b + 1] = 0.5 * (d_plus + d_minus)
    end

    # Normalise away tiny floating-point drift (PE is unitary so total probability
    # is exactly 1 mathematically; renormalisation only catches O(eps) drift).
    s = sum(pmf)
    if s > 0 && abs(s - 1.0) > 1e-12
        @inbounds for b in 1:Np
            pmf[b] /= s
        end
    end
    pmf
end

# Squared Dirichlet kernel: |sin(N x) / (N sin(x))|², with safe limit at x → 0
@inline function _dirichlet_sq(N::Float64, x::Float64)::Float64
    # Reduce x to the principal branch (-π, π] to avoid catastrophic cancellation
    # for large b. Period of |sin(N x)/(N sin x)|² is π in x, so reduce mod π.
    y = x - π * round(x / π)
    if abs(y) < 1e-9
        # Limit value: lim_{y→0} sin(N y)/(N sin(y)) = 1
        return 1.0
    end
    s_top = sin(N * y)
    s_bot = sin(y)
    return (s_top / (N * s_bot))^2
end

"""
    reconstruct_theta(b::Int, p::Int) -> Float64

PRR Eq. (29): map counting outcome `b` to a θ estimate in `[0, π/2]`:

    θ̂ = (b π) / 2^p          if b ≤ 2^{p-1}
    θ̂ = π − (b π) / 2^p      otherwise

Combined with `â = sin²(θ̂)` and `M̂ = round(n_states · â)` to recover the
marked count.
"""
function reconstruct_theta(b::Int, p::Int)::Float64
    Np = 1 << p
    0 <= b < Np || throw(ArgumentError("b must be in [0, 2^p), got $b"))
    if b <= (Np >> 1)
        return b * π / Np
    else
        return π - b * π / Np
    end
end

"""
    sample_pe_outcome(theta::Float64, p::Int, rng::AbstractRNG) -> Int

Inverse-CDF sample of `b ~ P(b | θ)` from the closed-form PMF (Eq.
`pe_pmf`). O(2^p) to build the CDF + O(log 2^p) binary search per draw.
"""
function sample_pe_outcome(theta::Float64, p::Int, rng::AbstractRNG)::Int
    pmf = pe_pmf(theta, p)
    Np = 1 << p
    # Inline cumsum + clamp to avoid an extra alloc for the CDF; reuse pmf as cdf.
    @inbounds for i in 2:Np
        pmf[i] += pmf[i - 1]
    end
    pmf[Np] = 1.0  # numerical lock
    u = rand(rng)
    idx = searchsortedfirst(pmf, u)
    idx = clamp(idx, 1, Np)
    return idx - 1  # 0-indexed b
end

#==============================================================================#
# High-level attempt — (â, M̂, b, oracle_cost)
#==============================================================================#

"""
    QuantumCountingResult

Outcome of one PE counting call.

# Fields
- `a_hat::Float64`: amplitude estimate ∈ [0, 1]
- `M_hat::Int`: marked-count estimate `round(n_states · a_hat)`
- `b_drawn::Int`: counting register outcome
- `oracle_cost::Int`: total oracle calls used = `2^p - 1`
- `theta_hat::Float64`: arcsin(√a_hat); cached for downstream `k̂*` derivation
"""
struct QuantumCountingResult
    a_hat::Float64
    M_hat::Int
    b_drawn::Int
    oracle_cost::Int
    theta_hat::Float64
end

"""
    quantum_counting_attempt(qc, a_true, rng) -> QuantumCountingResult

Run one PE counting attempt by sampling the closed-form outcome distribution.
Single-attempt success rate ≥ 8/π² ≈ 0.81 (BHMT 2002 Theorem 12).

# Arguments
- `qc::QuantumCountingPE`: configuration (p, n_states)
- `a_true::Float64`: true marked fraction M/N, known to the classical
  simulator from the enumerated landscape. The PE outcome distribution depends
  only on θ_true = arcsin(√a_true).
- `rng::AbstractRNG`

# Returns
- `QuantumCountingResult`; `oracle_cost` is the number of oracle calls charged.
"""
function quantum_counting_attempt(
    qc::QuantumCountingPE,
    a_true::Float64,
    rng::AbstractRNG = default_rng(),
)::QuantumCountingResult
    isfinite(a_true) && 0.0 <= a_true <= 1.0 ||
        throw(ArgumentError("a_true must be in [0, 1], got $a_true"))

    theta_true = asin(sqrt(a_true))
    b = sample_pe_outcome(theta_true, qc.p, rng)
    theta_hat = reconstruct_theta(b, qc.p)
    a_hat = sin(theta_hat)^2
    M_hat = clamp(round(Int, qc.n_states * a_hat), 0, qc.n_states)
    QuantumCountingResult(a_hat, M_hat, b, counting_oracle_cost(qc), theta_hat)
end
