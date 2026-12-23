# The `:flash_mma` tests once per NON-default setting of its compile-time preferences (docs/src/preferences.md): the normal run
# only ever sees the defaults, so `deterministic_dbias`, `output_residual` and `scale_in_scores = false` would go untested. A
# preference is read when the package compiles, so each variant is a process of its own, with a fresh kernel cache.
#
#     julia --project=test test/variants.jl                 # every variant
#     julia --project=test test/variants.jl det resid       # just these
#     LTA_VARIANT_TESTS="attention_mma launch ext_reactant" julia --project=test test/variants.jl      # other test tokens
#
# `test/LocalPreferences.toml` is put back as it was. The log of each variant is `lta_variant_<name>.log` in the working directory;
# a failing variant does not stop the run, its exit code is in the summary. On CUDA, `test/bench/kernels/a40_matrix.jl` runs the
# same variants with the accuracy and speed stages as well.

using LuxTriangleAttention

const LTA = LuxTriangleAttention
const Pref = LTA.Preferences
const ROOT = abspath(joinpath(@__DIR__, ".."))
const PROJECT = joinpath(ROOT, "test")
const PREFS = joinpath(PROJECT, "LocalPreferences.toml")
const TESTS = split(get(ENV, "LTA_VARIANT_TESTS", "attention_mma launch gpu"))
const JULIA = Base.julia_cmd()
const PREFKEYS = ("deterministic_dbias", "scale_in_scores", "output_residual")

# name => the modes: deterministic_dbias, scale_in_scores, output_residual
const VARIANTS = [
    "det" => (true, true, false),
    "resid" => (false, true, true),
    "sis_off" => (false, false, false),
    "all" => (true, true, true),
]

wanted = isempty(ARGS) ? first.(VARIANTS) : ARGS
unknown = setdiff(wanted, first.(VARIANTS))
isempty(unknown) || error("unknown variant(s) $unknown; known: $(first.(VARIANTS))")

# What a fresh process, after the preference change, compiled the package with: a variant can never silently be another one.
function compiled_modes(env)
    code = "using LuxTriangleAttention; L = LuxTriangleAttention; println((L.DET_DBIAS, L.SCALE_IN_SCORES, L.OUTPUT_RESID))"
    return strip(read(addenv(Cmd(`$JULIA --project=$PROJECT -e $code`; dir=ROOT), env...), String))
end

# All three keys are always written: Julia's compile cache matches on the keys a build recorded, so a build made with one key unset
# is taken for the build of a different setting.
function run_variant(name, modes)
    Pref.set_preferences!(LTA, (k => m for (k, m) in zip(PREFKEYS, modes))...; force=true)
    env = ["KERNELDISPATCH_CACHE" => mktempdir()]
    got = compiled_modes(env)
    got == string(modes) || error("variant $name: the package compiled with $got, not $modes")
    log = abspath("lta_variant_$name.log")
    println("[$name] $(join(TESTS, " ")) -> $log")
    cmd = addenv(Cmd(`$JULIA --project=$PROJECT $(joinpath(PROJECT, "runtests.jl")) $TESTS`; dir=ROOT, ignorestatus=true), env...)
    code = open(io -> run(pipeline(cmd; stdout=io, stderr=io)).exitcode, log, "w")
    rm(only(last.(env)); recursive=true, force=true)
    return code
end

saved = isfile(PREFS) ? read(PREFS, String) : nothing
results = Pair{String,Int}[]
try
    for (name, modes) in VARIANTS
        name in wanted && push!(results, name => run_variant(name, modes))
    end
finally
    saved === nothing ? rm(PREFS; force=true) : write(PREFS, saved)
end

println("\nvariant  exit code (0 = every test passed)")
foreach(((n, c),) -> println(rpad(n, 9), c), results)
any(!iszero ∘ last, results) && exit(1)
