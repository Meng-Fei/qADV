#!/usr/bin/env julia
"""
Hybrid structured quantum attacker (Supplementary Note 12): the outer greedy search and
slot schedule of Sparse-RS, with BBHT searching each local neighbourhood.

Each step:
  1. p_t = sparse_rs_p_schedule(step; p_init)         (same schedule as Sparse-RS)
  2. m_t = max(round(p_t * K), 1), raised to --min-slots
  3. choose m_t pixel slots at random and keep the bits of the others: local space S,
     |S| = 2^(bpp * m_t)
  4. BBHT on S for {z' in S : E(z') < E_best}, lambda = 6/5, marked count unknown
  5. accept an improving candidate (greedy, as Sparse-RS); otherwise choose new slots

Oracle accounting (as in the paper):
  grover    = Grover iterations of all BBHT rounds
  classical = one E(z) check after each measurement
  counting  = 0 (BBHT needs no counting)
Enumerating the local space to find its marked set is a simulator shortcut and is not
charged, as in the analytic Grover simulation of Vanilla Grover.

With p_init = 0.3 and K <= 3, m_t = 1: each step rewrites one 7-bit slot, N_local = 128.

Usage:
  julia -t 8 --project=. scripts/run_hybrid_sparse_bbht.jl --landscape-dir DIR --output-dir DIR \\
      --t-max 1000000 --n-seeds 10 --p-init 0.3 --min-slots 1
Chains are written as cells/<dataset>_img<idx>/raw/chain_history_SparseGAS_seed<seed>.csv
in the format of run_attack_benchmark.jl.
"""

# Activate the repository environment unless --project already did.
let cand = get(ENV, "QADV_PROJECT", joinpath(@__DIR__, ".."))
    if isfile(joinpath(cand, "Project.toml")) && Base.active_project() != abspath(joinpath(cand, "Project.toml"))
        using Pkg
        Pkg.activate(cand)
    end
end

using qADV: sparse_rs_p_schedule
using HDF5
using Printf
using Random
using Base.Threads

const METHOD_LABEL = "SparseGAS"
const METHOD_OFFSET = 5_000_000     # distinct from Vanilla Grover (2M), GAS (3M), Sparse-RS (4M)
const CSV_HEADER = "seed,step,z,E_z,is_solution,cum_oracle_counting," *
                   "cum_oracle_grover,cum_oracle_classical,cum_oracle_total"

# ---------------------------------------------------------------- CLI
function parse_args(argv)
    o = Dict("landscape-dir"=>"", "output-dir"=>"", "t-max"=>"1000000",
             "n-seeds"=>"10", "p-init"=>"0.3", "min-slots"=>"1",
             "bits-per-pixel"=>"7", "budget-factor"=>"4.0")
    i = 1
    while i <= length(argv)
        a = argv[i]
        startswith(a, "--") || error("unexpected arg: $a")
        k = a[3:end]
        haskey(o, k) || error("unknown option --$k")
        i + 1 <= length(argv) || error("--$k needs a value")
        o[k] = argv[i+1]; i += 2
    end
    isempty(o["landscape-dir"]) && error("--landscape-dir required")
    isempty(o["output-dir"]) && error("--output-dir required")
    return o
end

# ---------------------------------------------------------------- local space
"""Slot p (1-indexed) holds bits [(p-1)*bpp, p*bpp) of z. Returns z with the given
slots set to vals."""
@inline function splice_slots(z::Int, slots::Vector{Int}, vals::Vector{Int}, bpp::Int)
    mask_one = (1 << bpp) - 1
    out = z
    @inbounds for (s, v) in zip(slots, vals)
        sh = (s - 1) * bpp
        out = (out & ~(mask_one << sh)) | (v << sh)
    end
    return out
end

"""Enumerate the local space S (|S| = 2^(bpp*m)). Simulator shortcut, not charged."""
function local_space(z::Int, slots::Vector{Int}, bpp::Int)
    m = length(slots)
    n_loc = 1 << (bpp * m)
    out = Vector{Int}(undef, n_loc)
    vals = Vector{Int}(undef, m)
    mask_one = (1 << bpp) - 1
    @inbounds for idx in 0:(n_loc - 1)
        for j in 1:m
            vals[j] = (idx >> ((j - 1) * bpp)) & mask_one
        end
        out[idx + 1] = splice_slots(z, slots, vals, bpp)
    end
    return out
end

# ---------------------------------------------------------------- local BBHT
"""
BBHT on the local space S for {z' : Ez[z'+1] < τ}, within ceil(budget_factor * sqrt(N_loc))
queries. Returns (z_found | nothing, grover_iters, classical_checks).
BBHT (Boyer et al. 1998): m starts at 1; each round applies j ~ U{0..floor(m)-1} Grover
iterations and measures; on failure m <- min(λ m, sqrt(N_loc)). The outcome is sampled with
the analytic success probability sin^2((2j+1)θ), θ = arcsin sqrt(M_loc/N_loc).
"""
function bbht_local(Ez::Vector{Float64}, S::Vector{Int}, τ::Float64,
                    rng::AbstractRNG; λ::Float64 = 6/5, budget_factor::Float64 = 4.0)
    n_loc = length(S)
    marked = Int[]
    @inbounds for (i, z) in enumerate(S)
        Ez[z + 1] < τ && push!(marked, i)
    end
    n_marked = length(marked)

    grover_iters = 0
    classical = 0
    max_oracle = ceil(Int, budget_factor * sqrt(n_loc))
    m = 1.0
    sqrt_n = sqrt(n_loc)

    θ = n_marked == 0 ? 0.0 : asin(sqrt(n_marked / n_loc))

    while grover_iters + classical < max_oracle
        j = rand(rng, 0:max(0, floor(Int, m) - 1))
        grover_iters += j
        classical += 1                      # one E(z) check of the measured state

        idx = if n_marked == 0
            rand(rng, 1:n_loc)              # no marked state: uniform outcome
        else
            p_hit = sin((2j + 1) * θ)^2
            if rand(rng) < p_hit
                marked[rand(rng, 1:n_marked)]
            else
                # uniform over the unmarked states (rejection sampling)
                local c = rand(rng, 1:n_loc)
                while insorted(c, marked)
                    c = rand(rng, 1:n_loc)
                end
                c
            end
        end

        z_meas = S[idx]
        if Ez[z_meas + 1] < τ
            return (z_meas, grover_iters, classical)
        end
        m = min(m * λ, sqrt_n)
    end
    return (nothing, grover_iters, classical)
end

# ---------------------------------------------------------------- one chain
function run_chain(io::IO, Ez::Vector{Float64}, n_qubits::Int, n_pixels::Int,
                   bpp::Int, seed::Int, T_max::Int, p_init::Float64,
                   min_slots::Int, budget_factor::Float64)
    rng = MersenneTwister(seed)
    N = length(Ez)

    z_best = rand(rng, 0:(N - 1))
    E_best = Ez[z_best + 1]
    cum_g = 0; cum_c = 1            # the initial state costs one E(z) query
    step = 0
    println(io, @sprintf("%d,%d,%d,%.10g,%s,0,%d,%d,%d",
                         seed, step, z_best, E_best, E_best <= 0 ? "true" : "false",
                         cum_g, cum_c, cum_g + cum_c))

    # nominal number of steps for the p schedule
    nominal_steps = max(100, T_max ÷ 50)

    while cum_g + cum_c < T_max
        step += 1
        p_t = sparse_rs_p_schedule(step, p_init, nominal_steps; rescale = true)
        m_t = max(round(Int, p_t * n_pixels), 1, min_slots)
        m_t = min(m_t, n_pixels)

        slots = randperm(rng, n_pixels)[1:m_t]
        S = local_space(z_best, slots, bpp)
        (z_new, g, c) = bbht_local(Ez, S, E_best, rng; budget_factor = budget_factor)
        cum_g += g; cum_c += c

        z_rec = z_new === nothing ? z_best : z_new
        if z_new !== nothing
            z_best = z_new
            E_best = Ez[z_best + 1]
        end
        println(io, @sprintf("%d,%d,%d,%.10g,%s,0,%d,%d,%d",
                             seed, step, z_rec, Ez[z_rec + 1],
                             Ez[z_rec + 1] <= 0 ? "true" : "false",
                             cum_g, cum_c, cum_g + cum_c))
        step > 10_000_000 && break      # safety bound
    end
end

# ---------------------------------------------------------------- main
function main()
    o = parse_args(ARGS)
    land = o["landscape-dir"]; out = o["output-dir"]
    T_max = parse(Int, o["t-max"]); n_seeds = parse(Int, o["n-seeds"])
    p_init = parse(Float64, o["p-init"]); min_slots = parse(Int, o["min-slots"])
    bpp = parse(Int, o["bits-per-pixel"])
    bf = parse(Float64, o["budget-factor"])

    files = sort(filter(f -> endswith(f, ".h5"), readdir(land; join = true)))
    isempty(files) && error("no h5 in $land")
    println("[hybrid] $(length(files)) landscapes, $(n_seeds) seeds, " *
            "T_max=$(T_max), p_init=$(p_init), min_slots=$(min_slots), " *
            "threads=$(nthreads())")

    tasks = Tuple{String,Int}[]
    for f in files, s in 1:n_seeds
        push!(tasks, (f, s))
    end

    done = Threads.Atomic{Int}(0)
    @threads for (f, s) in tasks
        Ez_raw, meta = h5open(f, "r") do h
            (read(h["Ez"]), Dict(k => read_attribute(h["metadata"], k)
                                 for k in keys(attributes(h["metadata"]))))
        end
        Ez = Vector{Float64}(Ez_raw)
        n_qubits = Int(meta["n_qubits"])
        n_pixels = Int(meta["n_pixels"])
        img_idx = Int(meta["image_index"])
        n_pixels >= 1 || error("hybrid requires independent K-pixel layout, got $n_pixels")

        cell = "$(meta["dataset"])_img$(img_idx)"
        raw = joinpath(out, "cells", cell, "raw")
        mkpath(raw)
        seed = img_idx * 10_000 + s + METHOD_OFFSET
        path = joinpath(raw, "chain_history_$(METHOD_LABEL)_seed$(seed).csv")
        if isfile(path) && filesize(path) > 0
            Threads.atomic_add!(done, 1); continue
        end
        tmp = path * ".tmp"
        open(tmp, "w") do io
            println(io, CSV_HEADER)
            run_chain(io, Ez, n_qubits, n_pixels, bpp, seed, T_max,
                      p_init, min_slots, bf)
        end
        mv(tmp, path; force = true)
        d = Threads.atomic_add!(done, 1) + 1
        d % 25 == 0 && println("  $(d)/$(length(tasks)) chains")
    end
    println("[hybrid] DONE — $(done[])/$(length(tasks)) chains")
end

main()
