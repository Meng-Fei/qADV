#!/usr/bin/env julia
# run_attack_benchmark.jl — run the attack chains on a directory of energy
# landscape HDF5 files.
#
# Usage (Julia ≥ 1.9, multi-threaded), from the repository root:
#     julia -t 60 --project=. scripts/run_attack_benchmark.jl \
#             --landscape-dir   <input>/<dataset>-<encoding>-<config>/ \
#             --output-dir      <output>/<dataset>-<encoding>-<config>/ \
#             --t-max           10000 \
#             --n-seeds         10 \
#             --p-init          0.3
#
# Optional depolarizing-noise sweep:
#     --noise-p-eq 0,1e-3,5e-3,1e-2
#
# Each <input>/<...>/*.h5 file must follow the schema produced by
# `landscape_gen/ez_landscape.py`. For every landscape the script writes
# `<output>/<...>/cells/<dataset>_img<idx>/raw/chain_history_<method>[_p<rate>]_seed<n>.csv`.
#
# Distinct-hit termination is OFF by default (chains run until cum_oracle
# ≥ T_max). `--n-distinct-hits 2` stops a chain at its second distinct hit.

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using qADV
using qADV: PauliNoiseChannel, pauli_noise_symmetric
using HDF5
using Printf
using Dates
using Base.Threads

include(joinpath(@__DIR__, "chain_runners.jl"))

# ============================================================================
# CLI parsing
# ============================================================================

function _parse_cli(args::Vector{String})
    opts = Dict{String, String}(
        "landscape-dir"   => "",
        "output-dir"      => "",
        "t-max"           => "10000",
        "n-seeds"         => "10",
        "p-init"          => "0.3",
        "n-distinct-hits" => "0",      # 0 = no early-stop on distinct hits
        "noise-p-eq"      => "0.0",    # CSV list, e.g. "0,1e-3,5e-3,1e-2"
        "methods"         => "SparseRS,GASBBHT,VanillaGrover,BBHTOnly",
    )
    i = 1
    while i <= length(args)
        a = args[i]
        startswith(a, "--") || error("unknown positional argument: $a")
        key = a[3:end]
        haskey(opts, key) || error("unknown flag: --$key")
        i + 1 <= length(args) || error("--$key needs a value")
        opts[key] = args[i + 1]
        i += 2
    end
    isempty(opts["landscape-dir"]) && error("--landscape-dir is required")
    isempty(opts["output-dir"])    && error("--output-dir is required")
    return opts
end

# ============================================================================
# HDF5 landscape loader (matches ez_landscape.py output schema).
# ============================================================================

function load_Ez_from_landscape(h5_path::String)
    h5 = h5open(h5_path, "r")
    Ez = Float64.(read(h5["Ez"]))
    meta_grp = h5["metadata"]
    meta = Dict{String,Any}()
    for k in keys(HDF5.attributes(meta_grp))
        meta[k] = read_attribute(meta_grp, k)
    end
    close(h5)
    return Ez, meta
end

# ============================================================================
# Driver
# ============================================================================

# Per-task tuple shared by the worker pool; declared at module scope so
# closures inside `main` can reference it as an argument annotation.
const BenchTask = Tuple{NamedTuple, Symbol, Float64, Int}

function main()
    opts        = _parse_cli(ARGS)
    landscape_dir = opts["landscape-dir"]
    out_root      = opts["output-dir"]
    T_max         = parse(Int, opts["t-max"])
    n_seeds       = parse(Int, opts["n-seeds"])
    p_init        = parse(Float64, opts["p-init"])
    n_distinct    = parse(Int, opts["n-distinct-hits"])
    noise_levels  = [parse(Float64, s) for s in split(opts["noise-p-eq"], ",")]
    methods       = [Symbol(s) for s in split(opts["methods"], ",")]

    isdir(landscape_dir) || error("landscape dir missing: $landscape_dir")
    h5s = sort(filter(p -> endswith(p, ".h5"), readdir(landscape_dir, join=true)))
    isempty(h5s) && error("no .h5 files in $landscape_dir")
    mkpath(out_root)

    println("[$(now())] [bench] start | landscapes=$(length(h5s)) methods=$methods")
    println("                       T_max=$T_max n_seeds=$n_seeds noise=$noise_levels")
    flush(stdout)

    # Build per-cell setups: read every Ez upfront. ImageNet n=19: 4 MB / cell;
    # 50 cells = 200 MB, fits in RAM.
    cell_setups = NamedTuple[]
    for h5_path in h5s
        Ez, meta = load_Ez_from_landscape(h5_path)
        n_qubits = Int(meta["n_qubits"])
        dataset = string(meta["dataset"])
        image_index = Int(meta["image_index"])
        n_position_bits = if haskey(meta, "n_position_bits")
            Int(meta["n_position_bits"])
        elseif haskey(meta, "x_bits") && haskey(meta, "y_bits")
            Int(meta["x_bits"]) + Int(meta["y_bits"])
        else
            error("h5 metadata missing n_position_bits / (x_bits, y_bits): $h5_path")
        end
        color_bits_per_channel = haskey(meta, "color_bits_per_channel") ?
            collect(Int, meta["color_bits_per_channel"]) :
            error("h5 metadata missing color_bits_per_channel: $h5_path")

        n_pixels_raw = haskey(meta, "n_pixels") ? Int(meta["n_pixels"]) : 1
        n_pixels, pixel_layout = if n_pixels_raw == -2
            (2, :correlated_2pixel)
        elseif n_pixels_raw >= 1
            (n_pixels_raw, :independent)
        else
            error("h5 invalid n_pixels=$n_pixels_raw: $h5_path")
        end

        cell_dir = joinpath(out_root, "cells", "$(dataset)_img$(image_index)", "raw")
        mkpath(cell_dir)
        push!(cell_setups, (
            cell_dir = cell_dir, h5_path = h5_path, Ez = Ez,
            n_qubits = n_qubits, n_position_bits = n_position_bits,
            color_bits_per_channel = color_bits_per_channel,
            n_pixels = n_pixels, pixel_layout = pixel_layout,
            dataset = dataset, image_index = image_index,
        ))
    end

    # Build flat task list: (cell, method, noise_level, seed_offset).
    tasks = BenchTask[]
    for cs in cell_setups, method in methods, p_eq in noise_levels
        # Sparse-RS is classical and sees no quantum noise; it runs only at p = 0.
        method in (:SparseRS, :SparseRS_Walk, :Uniform) && p_eq > 0.0 && continue
        for seed_offset in 1:n_seeds
            push!(tasks, (cs, method, p_eq, seed_offset))
        end
    end
    println("[$(now())] [bench] task list: $(length(tasks)) chains across $(length(cell_setups)) cells")
    flush(stdout)

    # Worker pool: parallel chain replay.
    progress = Atomic{Int}(0)
    failed   = Atomic{Int}(0)
    n_total  = length(tasks)

    function _run_one(task::BenchTask)
        (cs, method, p_eq, seed_offset) = task
        target_distinct = n_distinct > 0 ? n_distinct : typemax(Int)
        chain_seed = cs.image_index * 10_000 + seed_offset + _method_seed_offset(method)
        method_label_str = METHOD_DISPLAY_NAME[method]
        suffix = p_eq > 0.0 ? "_p$(p_eq)" : ""
        fname = "chain_history_$(method_label_str)$(suffix)_seed$(chain_seed).csv"
        csv_path = joinpath(cs.cell_dir, fname)
        # Skip a chain whose CSV already reaches T_max; otherwise (re)run it.
        if isfile(csv_path) && _last_cum_total(csv_path) >= T_max
            atomic_add!(progress, 1)
            return
        end
        channel = p_eq > 0.0 ? pauli_noise_symmetric(cs.n_qubits, p_eq;
                                                      seed = chain_seed) :
                                nothing
        try
            io = open_chain_csv(csv_path)
            try
                _dispatch_chain(method, io, seed_offset,
                                 cs.Ez, cs.n_qubits, 0.0;
                                 T_max = T_max, seed = chain_seed,
                                 sparse_rs_p_init = p_init,
                                 n_position_bits = cs.n_position_bits,
                                 color_bits_per_channel = cs.color_bits_per_channel,
                                 n_pixels = cs.n_pixels,
                                 pixel_layout = cs.pixel_layout,
                                 channel = channel,
                                 n_distinct_hits_target = target_distinct)
            finally
                close(io)
            end
        catch e
            atomic_add!(failed, 1)
            @warn "chain replay failed" cell=cs.cell_dir method=method p_eq=p_eq seed=chain_seed exception=(e, catch_backtrace())
        end
        atomic_add!(progress, 1)
    end

    chan = Channel{BenchTask}(max(n_total, 1))
    for t in tasks; put!(chan, t); end
    close(chan)
    monitor = Threads.@spawn begin
        last = 0
        t0 = time()
        while progress[] < n_total
            sleep(15.0)
            cur = progress[]
            if cur > last
                elapsed = time() - t0
                eta = elapsed * (n_total - cur) / max(cur, 1)
                println(@sprintf("[%s] [bench] %d/%d (%.1f%%) elapsed=%.1fs eta=%.1fs failed=%d",
                                 now(), cur, n_total, 100*cur/n_total,
                                 elapsed, eta, failed[]))
                flush(stdout)
                last = cur
            end
        end
    end
    n_workers = max(1, nthreads() - 1)
    workers = Base.Task[]
    for _ in 1:n_workers
        push!(workers, Threads.@spawn begin
            for t in chan
                _run_one(t)
            end
        end)
    end
    foreach(wait, workers)
    try; wait(monitor); catch; end

    println("[$(now())] [bench] DONE — $(progress[])/$(n_total) chains, $(failed[]) failures")
end

# Read the last row of a chain CSV and return cum_oracle_total. Returns -1
# when the file is empty or only contains the header.
function _last_cum_total(csv_path::AbstractString)::Int
    isfile(csv_path) || return -1
    last_total = -1
    open(csv_path, "r") do io
        readline(io)  # header
        for line in eachline(io)
            isempty(strip(line)) && continue
            parts = split(line, ',')
            length(parts) >= 9 || continue
            cum = tryparse(Int, strip(parts[9]))
            cum === nothing || (last_total = cum)
        end
    end
    last_total
end

main()
