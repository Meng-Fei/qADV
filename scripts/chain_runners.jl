# chain_runners.jl — one attack chain per (landscape, method, seed), written
# step by step to a CSV. Oracle accounting: 1 oracle = 1 E(z) query.
#
# Included by scripts/run_attack_benchmark.jl, which provides the driver.

using qADV
using qADV: PauliNoiseChannel, sample_grover,
            noisy_grover_search,
            sample as qsample_sample, step_gas!, noisy_step_gas!,
            GroverAnalytic_with_counting
using Random: MersenneTwister, rand

#==============================================================================#
# Method registry + display labels
#==============================================================================#

const METHOD_REGISTRY = (:VanillaGrover, :GASBBHT, :SparseRS,
                         :BBHTOnly, :GASBBHT_NoFloor, :GASCount,
                         :SparseRS_Walk, :Uniform)
const DEFAULT_METHODS = (:VanillaGrover, :GASBBHT, :SparseRS, :BBHTOnly)

const METHOD_DISPLAY_NAME = Dict(
    :VanillaGrover   => "vanilla_Grover",
    :GASBBHT         => "GAS-BBHT",
    :SparseRS        => "Sparse-RS",
    :BBHTOnly        => "BBHT-only",         # BBHT with the threshold fixed at 0
    # Component-ablation variants (Supplementary Note 11):
    :GASBBHT_NoFloor => "GAS-BBHT-NoFloor",  # threshold tightening without the floor at 0
    :GASCount        => "GAS-Count",         # threshold tightening with counting instead of BBHT
    # Classical controls (Supplementary Note 12; Uniform also in Figure 1):
    :SparseRS_Walk   => "S1_walk",           # Sparse-RS proposals, every proposal accepted
    :Uniform         => "S2_uniform",        # each candidate drawn uniformly from {0,...,N-1}
)

method_label(method::Symbol)::String = METHOD_DISPLAY_NAME[method]

#==============================================================================#
# Per-step CSV writer (streaming append, no buffer)
#==============================================================================#

const CHAIN_HEADER = "seed,step,z,E_z,is_solution,cum_oracle_counting,cum_oracle_grover,cum_oracle_classical,cum_oracle_total"

function open_chain_csv(path::AbstractString)::IO
    io = open(path, "w")
    println(io, CHAIN_HEADER)
    flush(io)
    io
end

function write_step_row!(io::IO, seed::Int, step::Int, z::Int, E_z::Float64,
                          is_solution::Bool,
                          cum_counting::Int, cum_grover::Int, cum_classical::Int)
    cum_total = cum_counting + cum_grover + cum_classical
    println(io, seed, ",", step, ",", z, ",", E_z, ",", is_solution, ",",
            cum_counting, ",", cum_grover, ",", cum_classical, ",", cum_total)
    flush(io)
    return nothing
end

#==============================================================================#
# ChainResult / OracleCounters
#==============================================================================#

struct ChainResult
    method::String                       # display label
    method_symbol::Symbol
    seed::Int
    seed_offset::Int
    first_hit_oracle::Union{Int, Nothing}
end

mutable struct OracleCounters
    counting::Int    # quantum counting subroutine (vanilla Grover bootstrap only)
    grover::Int      # Grover iterations
    classical::Int   # classical E(z) lookups (marked check + Sparse-RS proposals)
end
OracleCounters() = OracleCounters(0, 0, 0)
total(c::OracleCounters) = c.counting + c.grover + c.classical

#==============================================================================#
# 1) Vanilla Grover with quantum counting
#==============================================================================#

function run_chain_VanillaGrover!(io::IO, seed_offset::Int,
                                   Ez::Vector{Float64}, n_qubits::Int,
                                   threshold::Float64;
                                   T_max::Int, seed::Int,
                                   channel::Union{Nothing, PauliNoiseChannel} = nothing,
                                   n_distinct_hits_target::Int = typemax(Int),
                                   early_stop_on_first_hit::Bool = false)
    sampler = VanillaGroverSampler(n_qubits, Ez;
                                    threshold = threshold, seed = seed,
                                    channel = channel)
    counters = OracleCounters()
    first_hit = nothing
    step_idx = 0
    k_star = max(1, sampler.k_star)

    # Quantum-counting cost (Brassard et al. 2002), paid once at chain start.
    counters.counting = sampler.counting_oracle

    target_distinct = n_distinct_hits_target
    distinct_hits = Set{Int}()

    # Per attempt: k_star quantum Grover iterations + 1 classical marked check.
    while total(counters) < T_max && length(distinct_hits) < target_distinct
        step_idx += 1
        attempts = 0
        z = -1
        e_cand = 0.0
        budget_remaining = T_max - total(counters)
        while true
            attempts += 1
            if sampler.channel === nothing
                z_cand = sample_grover(sampler.g, k_star, 1; rng = sampler.rng,
                                        marked_indices = sampler.solution_set)[1]
            else
                state = noisy_grover_search(sampler.ge, sampler.channel;
                                             iterations = k_star)
                z_cand = qsample_sample(state, 1; rng = sampler.rng)[1]
            end
            e_cand = Ez[z_cand + 1]
            if e_cand <= threshold
                z = z_cand
                break
            end
            # Retry-loop cap: stop attempting once we'd burn the remaining
            # budget for this step.
            if attempts * (k_star + 1) >= budget_remaining
                z = z_cand
                break
            end
            if attempts >= 10_000
                z = z_cand
                break
            end
        end
        counters.grover    += attempts * k_star
        counters.classical += attempts
        E_z = e_cand
        is_solution = E_z <= threshold
        if is_solution && first_hit === nothing
            first_hit = total(counters)
        end
        if is_solution
            push!(distinct_hits, z)
        end
        write_step_row!(io, seed, step_idx, z, E_z, is_solution,
                         counters.counting, counters.grover, counters.classical)
        if early_stop_on_first_hit && is_solution
            break
        end
    end
    ChainResult(method_label(:VanillaGrover), :VanillaGrover,
                seed, seed_offset, first_hit)
end

#==============================================================================#
# 2) GAS-BBHT
#==============================================================================#

function run_chain_GASBBHT!(io::IO, seed_offset::Int,
                             Ez::Vector{Float64}, n_qubits::Int,
                             threshold::Float64;
                             T_max::Int, seed::Int,
                             channel::Union{Nothing, PauliNoiseChannel} = nothing,
                             n_distinct_hits_target::Int = typemax(Int),
                             early_stop_on_first_hit::Bool = false,
                             E_init::Union{Float64, Nothing} = nothing,
                             threshold_floor::Union{Float64, Nothing} = 0.0,
                             stop_on_exhausted::Bool = false,
                             method_tag::Symbol = :GASBBHT)
    # Defaults give GAS-BBHT. Variants:
    #   E_init = 0.0, threshold_floor = 0.0  -> BBHT with the threshold fixed at 0
    #   threshold_floor = nothing            -> GAS-BBHT without the floor at 0
    # `stop_on_exhausted` ends the chain once τ ≤ min(Ez) (reachable only without
    # the floor): after that point best_z is argmin(Ez) and no new solution can
    # be found.
    sampler = GASBBHTSampler(n_qubits, Ez; seed = seed, channel = channel,
                              E_init = E_init, threshold_floor = threshold_floor)
    counters = OracleCounters()
    first_hit = nothing
    step_idx = 0
    E_min = minimum(Ez)
    target_distinct = n_distinct_hits_target
    distinct_hits = Set{Int}()

    while total(counters) < T_max && length(distinct_hits) < target_distinct
        # τ has clamped at the attack-success boundary (and threshold_floor=0
        # is the paper-default). If the floor is disabled and τ converges to
        # min(Ez), pad the rest of the budget with classical re-measurements
        # of the global minimum (1 oracle/step), uniform with how the other
        # methods exhaust T_max.
        if sampler.gas.current_threshold <= E_min
            best_z = sampler.gas.best_z
            best_E = sampler.gas.best_energy
            if stop_on_exhausted
                # One closing row at the exhaustion point, then stop.
                step_idx += 1
                counters.classical += 1
                first_hit === nothing && (first_hit = total(counters))
                write_step_row!(io, seed, step_idx, best_z, best_E, true,
                                 counters.counting, counters.grover, counters.classical)
                break
            end
            while total(counters) < T_max
                step_idx += 1
                counters.classical += 1
                first_hit === nothing && (first_hit = total(counters))
                write_step_row!(io, seed, step_idx, best_z, best_E, true,
                                 counters.counting, counters.grover, counters.classical)
            end
            break
        end

        step_idx += 1
        result = sampler.channel === nothing ?
                    step_gas!(sampler.gas) :
                    noisy_step_gas!(sampler.gas, sampler.channel)
        z = result.z_out
        k_used = sampler.gas.trajectory[end].k_used
        # Per round: k_used quantum Grover iterations + 1 classical marked check.
        counters.grover    += k_used
        counters.classical += 1
        E_z = Ez[z + 1]
        is_solution = E_z <= threshold
        if is_solution && first_hit === nothing
            first_hit = total(counters)
        end
        if is_solution
            push!(distinct_hits, z)
        end
        write_step_row!(io, seed, step_idx, z, E_z, is_solution,
                         counters.counting, counters.grover, counters.classical)
        if early_stop_on_first_hit && is_solution
            break
        end
    end

    ChainResult(method_label(method_tag), method_tag,
                seed, seed_offset, first_hit)
end

#==============================================================================#
# 2b) GAS-Count: threshold tightening with quantum counting instead of BBHT
#==============================================================================#

"""
    run_chain_GASCount!(io, seed_offset, Ez, n_qubits, threshold; T_max, seed, ...)

Same threshold-tightening loop as GAS-BBHT (random start `τ₀ = E(z₀)`,
floor at `τ = 0`), but the Grover iteration count of each round comes from
two-stage quantum counting instead of the BBHT randomized window. The marked
set `{z : E(z) < τ}` changes whenever τ drops, so counting is repeated after
every threshold change and `k* = max(1, round(π/(4θ̂) − 1/2))` is derived
from the new estimate.

Marking matches GAS: GAS marks `{E < τ}` and `GroverAnalytic_with_counting`
marks `{E ≤ E0}`, so `E0 = prevfloat(τ)` is passed.

Oracle accounting (1 oracle = 1 E(z) query):
- `counting`: counting cost of every `GroverAnalytic_with_counting` call
  (bootstrap + main attempt), summed over all threshold changes;
- `grover`: `k*` per Grover attempt, including attempts that miss under
  retry-until-marked;
- `classical`: one query of the measured state per attempt.
"""
function run_chain_GASCount!(io::IO, seed_offset::Int,
                              Ez::Vector{Float64}, n_qubits::Int,
                              threshold::Float64;
                              T_max::Int, seed::Int,
                              threshold_floor::Union{Float64, Nothing} = 0.0,
                              n_distinct_hits_target::Int = typemax(Int),
                              early_stop_on_first_hit::Bool = false)
    N = 1 << n_qubits
    rng = MersenneTwister(seed)
    E_min = minimum(Ez)

    # Random start as in GroverAdaptiveSearch; with the same seed the first
    # draw gives the same z₀ as the GAS-BBHT variants.
    z0 = rand(rng, 0:N-1)
    tau = Ez[z0 + 1]
    if threshold_floor !== nothing && tau < threshold_floor
        tau = threshold_floor
    end
    best_z = z0
    best_E = Ez[z0 + 1]

    counters = OracleCounters()
    first_hit = nothing
    step_idx = 0
    distinct_hits = Set{Int}()
    target_distinct = n_distinct_hits_target

    while total(counters) < T_max && length(distinct_hits) < target_distinct
        E0 = prevfloat(tau)                      # mark {E < τ} exactly
        if E0 <= E_min || count(e -> e <= E0, Ez) == 0
            # No marked state left; terminal.
            step_idx += 1
            counters.classical += 1
            first_hit === nothing && (first_hit = total(counters))
            write_step_row!(io, seed, step_idx, best_z, best_E, best_E <= threshold,
                             counters.counting, counters.grover, counters.classical)
            break
        end

        # Count the current marked set; k* comes from the estimate M̂.
        g = GroverAnalytic_with_counting(n_qubits, Ez; E0 = E0, rng = rng)
        counters.counting += g.counting_oracle_charge
        k_star = max(1, g.k_opt)

        # Retry until marked at this τ; each attempt costs k* + 1.
        z = -1
        E_z = 0.0
        attempts = 0
        budget_remaining = T_max - total(counters)
        while true
            attempts += 1
            z_cand = sample_grover(g, k_star, 1; rng = rng)[1]
            e_cand = Ez[z_cand + 1]
            if e_cand <= E0
                z = z_cand; E_z = e_cand
                break
            end
            if attempts * (k_star + 1) >= budget_remaining || attempts >= 10_000
                z = z_cand; E_z = e_cand
                break
            end
        end
        counters.grover    += attempts * k_star
        counters.classical += attempts

        step_idx += 1
        is_solution = E_z <= threshold
        if is_solution && first_hit === nothing
            first_hit = total(counters)
        end
        if is_solution
            push!(distinct_hits, z)
        end
        write_step_row!(io, seed, step_idx, z, E_z, is_solution,
                         counters.counting, counters.grover, counters.classical)

        # Threshold tightening with the same floor rule as GAS.
        if E_z < tau
            best_z = z
            best_E = E_z
            new_tau = E_z
            if threshold_floor !== nothing && new_tau < threshold_floor
                new_tau = threshold_floor
            end
            tau = new_tau
        end

        if early_stop_on_first_hit && is_solution
            break
        end
    end

    ChainResult(method_label(:GASCount), :GASCount,
                seed, seed_offset, first_hit)
end

#==============================================================================#
# 3) Sparse-RS (Croce et al. 2022, §4) in the encoded state space
#==============================================================================#

function run_chain_SparseRS!(io::IO, seed_offset::Int,
                              Ez::Vector{Float64}, n_qubits::Int,
                              threshold::Float64;
                              T_max::Int, seed::Int,
                              n_position_bits::Int,
                              color_bits_per_channel::Vector{Int},
                              n_pixels::Int = 1,
                              pixel_layout::Symbol = :independent,
                              p_init::Float64 = 0.3,
                              n_distinct_hits_target::Int = typemax(Int),
                              proposal::Symbol = :greedy)
    # proposal = :greedy   Sparse-RS (S0): local proposal from the best state,
    #                      accepted if it improves E or crosses the threshold.
    #            :walk     S1: same local proposal, every proposal accepted.
    #            :uniform  S2: z drawn uniformly, independent of the history.
    # All three start from the same z0 for a given seed.
    proposal in (:greedy, :walk, :uniform) || error("unknown proposal: $proposal")
    energy_func = z -> Ez[z + 1]
    sampler = SparseRSSampler(
        n_qubits, energy_func;
        p_init = p_init,
        rescale_schedule = true,
        n_pixels = n_pixels,
        pixel_layout = pixel_layout,
        n_position_bits = n_position_bits,
        color_bits_per_channel = color_bits_per_channel,
        seed = seed,
    )

    counters = OracleCounters()
    first_hit = nothing
    step_idx = 0

    rng_init = MersenneTwister(seed)
    initial_state = rand(rng_init, 0:(1 << n_qubits) - 1)
    counters.classical = 1
    best_state = initial_state
    best_E = Ez[initial_state + 1]

    target_distinct = n_distinct_hits_target
    distinct_hits = Set{Int}()
    n_steps_target = T_max  # used by sparse_rs_p_schedule's rescale denominator

    while counters.classical < T_max && length(distinct_hits) < target_distinct
        step_idx += 1
        proposed_state = if proposal === :uniform
            rand(sampler.rng, 0:(1 << n_qubits) - 1)
        else
            p_t = sparse_rs_p_schedule(step_idx, sampler.p_init, n_steps_target;
                                        rescale = sampler.rescale_schedule)
            m_t = max(round(Int, p_t * sampler.n_pixels), 1)
            qADV.propose(sampler, best_state, m_t)
        end
        proposed_E = Ez[proposed_state + 1]
        counters.classical += 1
        is_solution = proposed_E <= threshold
        # Greedy accept: improve over best OR cross the success boundary.
        # S1 and S2 accept every proposal.
        if proposal !== :greedy || proposed_E < best_E || is_solution
            best_state = proposed_state
            best_E = proposed_E
        end
        if is_solution && first_hit === nothing
            first_hit = total(counters)
        end
        if is_solution
            push!(distinct_hits, proposed_state)
        end
        write_step_row!(io, seed, step_idx, proposed_state, proposed_E, is_solution,
                         counters.counting, counters.grover, counters.classical)
    end

    tag = proposal === :greedy ? :SparseRS : proposal === :walk ? :SparseRS_Walk : :Uniform
    ChainResult(method_label(tag), tag,
                seed, seed_offset, first_hit)
end

#==============================================================================#
# Dispatch + per-method seed offset
#==============================================================================#

function _method_seed_offset(method::Symbol)::Int
    method === :VanillaGrover ? 2_000_000 :
    method === :GASBBHT       ? 3_000_000 :
    method === :SparseRS      ? 4_000_000 :
    # The variants share GAS-BBHT's offset, so with the same chain seed they
    # start from the same random z₀.
    method === :BBHTOnly        ? 3_000_000 :
    method === :GASBBHT_NoFloor ? 3_000_000 :
    method === :GASCount        ? 3_000_000 :
    # The classical controls share Sparse-RS's offset (same z₀).
    method === :SparseRS_Walk   ? 4_000_000 :
    method === :Uniform         ? 4_000_000 :
    error("unknown method: $method")
end

function _dispatch_chain(method::Symbol, io, seed_offset::Int,
                          Ez, n_qubits, threshold;
                          T_max, seed,
                          n_position_bits::Int,
                          color_bits_per_channel::Vector{Int},
                          n_pixels::Int = 1,
                          pixel_layout::Symbol = :independent,
                          sparse_rs_p_init::Float64 = 0.3,
                          channel::Union{Nothing, PauliNoiseChannel} = nothing,
                          n_distinct_hits_target::Int = typemax(Int),
                          early_stop_on_first_hit::Bool = false)
    if method === :VanillaGrover
        return run_chain_VanillaGrover!(io, seed_offset, Ez, n_qubits, threshold;
            T_max = T_max, seed = seed, channel = channel,
            n_distinct_hits_target = n_distinct_hits_target,
            early_stop_on_first_hit = early_stop_on_first_hit)
    elseif method === :GASBBHT
        return run_chain_GASBBHT!(io, seed_offset, Ez, n_qubits, threshold;
            T_max = T_max, seed = seed, channel = channel,
            n_distinct_hits_target = n_distinct_hits_target,
            early_stop_on_first_hit = early_stop_on_first_hit)
    elseif method === :SparseRS
        return run_chain_SparseRS!(io, seed_offset, Ez, n_qubits, threshold;
            T_max = T_max, seed = seed, p_init = sparse_rs_p_init,
            n_position_bits = n_position_bits,
            color_bits_per_channel = color_bits_per_channel,
            n_pixels = n_pixels, pixel_layout = pixel_layout,
            n_distinct_hits_target = n_distinct_hits_target)
    elseif method === :SparseRS_Walk || method === :Uniform
        return run_chain_SparseRS!(io, seed_offset, Ez, n_qubits, threshold;
            T_max = T_max, seed = seed, p_init = sparse_rs_p_init,
            n_position_bits = n_position_bits,
            color_bits_per_channel = color_bits_per_channel,
            n_pixels = n_pixels, pixel_layout = pixel_layout,
            n_distinct_hits_target = n_distinct_hits_target,
            proposal = method === :Uniform ? :uniform : :walk)
    elseif method === :BBHTOnly
        # τ fixed at the success boundary from the first round: marked set {E < 0}.
        return run_chain_GASBBHT!(io, seed_offset, Ez, n_qubits, threshold;
            T_max = T_max, seed = seed, channel = channel,
            n_distinct_hits_target = n_distinct_hits_target,
            early_stop_on_first_hit = early_stop_on_first_hit,
            E_init = 0.0, threshold_floor = 0.0, method_tag = :BBHTOnly)
    elseif method === :GASBBHT_NoFloor
        # Tightening continues below 0 towards argmin(Ez).
        return run_chain_GASBBHT!(io, seed_offset, Ez, n_qubits, threshold;
            T_max = T_max, seed = seed, channel = channel,
            n_distinct_hits_target = n_distinct_hits_target,
            early_stop_on_first_hit = early_stop_on_first_hit,
            E_init = nothing, threshold_floor = nothing,
            stop_on_exhausted = true, method_tag = :GASBBHT_NoFloor)
    elseif method === :GASCount
        return run_chain_GASCount!(io, seed_offset, Ez, n_qubits, threshold;
            T_max = T_max, seed = seed,
            n_distinct_hits_target = n_distinct_hits_target,
            early_stop_on_first_hit = early_stop_on_first_hit)
    else
        error("unknown method: $method")
    end
end
