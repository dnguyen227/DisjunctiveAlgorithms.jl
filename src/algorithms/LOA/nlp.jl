################################################################################
#                          NLP SUBPROBLEM
################################################################################
# The MOI subproblem path dispatches on the `SubproblemMethod` value
# `nothing`; a method object routes `build_subproblem`/`solve_nlp` to
# its own construction (see the `SubproblemMethod` docstring).
# Built once; each iteration overwrites the binary fixes in place
# and swaps the active disjuncts' rows. No big-M anywhere.
struct _Subproblem
    model::MOI.ModelLike
    variable_map::Dict{MOI.VariableIndex, MOI.VariableIndex}
    fixes::Dict{MOI.VariableIndex,
        MOI.ConstraintIndex{MOI.VariableIndex, MOI.EqualTo{Float64}}}
    rows::Vector{MOI.ConstraintIndex}
end

# A column for a problem variable, or a parameter at `value`
_add_nlp_variable(nlp::MOI.ModelLike, ::Nothing) = MOI.add_variable(nlp)
function _add_nlp_variable(nlp::MOI.ModelLike, value::Float64)
    return first(MOI.add_constrained_variable(nlp, MOI.Parameter(value)))
end

# One copy of the variables, bounds, binary fixes (at 0 until a
# combination is set), and global rows; disjunct rows depend on the
# combination and are the caller's. With `binaries_as_parameters` the
# binaries are parameters at 0 and carry no fixes.
function _add_copy(
    nlp::MOI.ModelLike,
    model::Optimizer,
    problem::_Problem;
    binaries_as_parameters::Bool = false
    )
    indicators = Set(problem.binaries)
    variable_map = Dict{MOI.VariableIndex, MOI.VariableIndex}(
        vi => _add_nlp_variable(nlp,
            binaries_as_parameters && vi in indicators ? 0.0 : nothing)
        for vi in problem.variables)
    for ci in problem.variable_cis
        vi = MOI.get(model.cache, MOI.ConstraintFunction(), ci)
        vi in indicators && continue
        MOI.add_constraint(nlp, variable_map[vi],
            MOI.get(model.cache, MOI.ConstraintSet(), ci))
    end
    fixes = Dict{MOI.VariableIndex,
        MOI.ConstraintIndex{MOI.VariableIndex, MOI.EqualTo{Float64}}}()
    binaries_as_parameters || for binary in problem.binaries
        fixes[binary] = MOI.add_constraint(nlp, variable_map[binary],
            MOI.EqualTo(0.0))
    end
    for ci in problem.linear_cis
        func = MOI.get(model.cache, MOI.ConstraintFunction(), ci)
        MOI.add_constraint(nlp, _map_to(variable_map, func),
            MOI.get(model.cache, MOI.ConstraintSet(), ci))
    end
    for (func, set) in problem.nonlinear_rows
        MOI.add_constraint(nlp, _map_to(variable_map, func), set)
    end
    return variable_map, fixes
end

# Point one copy at a combination: overwrite its binary fixes and add
# the active disjuncts' rows, returned so a reused copy can drop them.
function _fix_combination(
    nlp::MOI.ModelLike,
    variable_map::AbstractDict,
    fixes::AbstractDict,
    problem::_Problem,
    combination::AbstractDict
    )
    for (binary, value) in combination
        MOI.set(nlp, MOI.ConstraintSet(), fixes[binary],
            MOI.EqualTo(value ? 1.0 : 0.0))
    end
    rows = MOI.ConstraintIndex[]
    for disjunction in problem.disjunctions, disjunct in disjunction.disjuncts
        _disjunct_active(combination, disjunct) || continue
        for (func, set) in zip(disjunct.functions, disjunct.sets)
            push!(rows, MOI.add_constraint(nlp,
                _map_to(variable_map, func), set))
        end
    end
    return rows
end

"""
    build_subproblem(
        method,
        model::Optimizer,
        problem::_Problem
        )

Build the NLP subproblem of `problem` once per `optimize!`, as the
[`SubproblemMethod`](@ref) value `method` prescribes. The returned object
is passed to [`solve_nlp`](@ref) for every combination; its type is the
method's own. The default method `nothing` builds one MOI model from
`model`'s `nlp_solver`.
"""
function build_subproblem end

function build_subproblem(::Nothing, model::Optimizer, problem::_Problem)
    nlp = _instantiate(model.nlp_solver)
    variable_map, fixes = _add_copy(nlp, model, problem)
    MOI.set(nlp, MOI.ObjectiveSense(), problem.sense)
    objective = _map_to(variable_map, problem.objective)
    MOI.set(nlp, MOI.ObjectiveFunction{typeof(objective)}(), objective)
    return _Subproblem(nlp, variable_map, fixes, MOI.ConstraintIndex[])
end

function _set_warm_start(nlp::MOI.ModelLike, variable_map::AbstractDict, point)
    point === nothing && return
    for (vi, value) in point
        MOI.set(nlp, MOI.VariablePrimalStart(), variable_map[vi], value)
    end
    return
end

function _extract_point(
    nlp::MOI.ModelLike,
    problem::_Problem,
    variable_map::AbstractDict
    )
    return Dict{MOI.VariableIndex, Float64}(
        vi => MOI.get(nlp, MOI.VariablePrimal(), variable_map[vi])
        for vi in problem.variables)
end

"""
    solve_nlp(
        method,
        model::Optimizer,
        problem::_Problem,
        subproblem,
        combination::AbstractDict,
        warm_start;
        [time_limit::Float64 = Inf]
        )::NamedTuple

Solve the NLP `subproblem` built by [`build_subproblem`](@ref) with the
indicator binaries fixed to `combination` (binary => `Bool`), starting
from `warm_start`: a point keyed by `model`'s variable indices, or
`nothing`.

## Keyword Arguments
- `time_limit::Float64`: Deadline on the `time()` clock (not a duration);
  `Inf` for none.

## Returns
- `NamedTuple`: `(; combination, point, objective, feasible, status)`.
  `point` is keyed by `model`'s variable indices, or `nothing` when the
  NLP gave no point; `objective` is `Inf` unless `feasible`; `status` is
  the NLP's `MOI.TerminationStatusCode`.
"""
function solve_nlp end

# Solve the NLP at a fixed combination: overwrite the binary fixes,
# swap the active disjuncts' rows, and optimize. If infeasible, fall
# through to NLPF (a slacked version that always solves) so the master
# still gets a linearization site, not just a no-good cut.
function solve_nlp(
    ::Nothing,
    model::Optimizer,
    problem::_Problem,
    sub::_Subproblem,
    combination::AbstractDict,
    warm_start;
    time_limit::Float64 = Inf
    )
    for ci in sub.rows
        MOI.delete(sub.model, ci)
    end
    append!(empty!(sub.rows), _fix_combination(sub.model, sub.variable_map,
        sub.fixes, problem, combination))
    _set_warm_start(sub.model, sub.variable_map, warm_start)
    _cap_remaining_time(sub.model, time_limit)
    MOI.optimize!(sub.model)
    status = MOI.get(sub.model, MOI.TerminationStatus())
    if _solved_and_feasible(sub.model)
        return (combination = combination,
            point = _extract_point(sub.model, problem, sub.variable_map),
            objective = MOI.get(sub.model, MOI.ObjectiveValue()),
            feasible = true, status = status)
    end
    if MOI.get(model, UseNLPF())
        result = _solve_nlpf(model, problem, combination, warm_start;
            time_limit = time_limit)
        result === nothing || return (; result..., status = status)
    end
    return (combination = combination,
        point = nothing, objective = Inf, feasible = false, status = status)
end

# Several combinations at once, one at a time
function _solve_nlps(
    method,
    model::Optimizer,
    problem::_Problem,
    sub,
    combinations::AbstractVector,
    warm_start;
    time_limit::Float64 = Inf
    )
    return [solve_nlp(method, model, problem, sub, combination, warm_start;
        time_limit) for combination in combinations]
end

################################################################################
#                        EXAMODEL SUBPROBLEMS
################################################################################
"""
    ExaModelSubproblems()

`SubproblemMethod` value for an `nlp_solver` that is an
`ExaModels.Optimizer` (needs `using ExaModels`). The NLP, and with
[`UseNLPF`](@ref) its feasibility NLP, are each built once as an ExaModel
with the indicator binaries as parameters; each combination only sets the
binaries' parameter values and the start point. The optimizer's solver
function is then called on that model. When it is `MadNLP.madnlp`
(versions 0.10.3 to 0.11), one MadNLP solver per model is kept and
restarted instead, with the remaining time as its `max_wall_time`; with
any other solver `MOI.TimeLimitSec` is checked between NLP solves. The
models' rows never change, so every disjunct must be empty: write each
disjunct row as a global row gated by its indicator binary (e.g.
`g(x) - M (1 - z) <= 0`).
"""
struct ExaModelSubproblems end

################################################################################
#                       NLPF (FEASIBILITY SUBPROBLEM)
################################################################################
# Rows of `func in set` relaxed by the nonnegative slack `u`; an
# equality or interval relaxes on both sides
_nlpf_slacked_rows(func, u, set::MOI.LessThan{Float64}) =
    [(MOI.Utilities.operate(-, Float64, func, u), set)]
_nlpf_slacked_rows(func, u, set::MOI.GreaterThan{Float64}) =
    [(MOI.Utilities.operate(+, Float64, func, u), set)]
function _nlpf_slacked_rows(func, u, set::MOI.EqualTo{Float64})
    return _nlpf_slacked_rows(func, u, MOI.Interval(set.value, set.value))
end
function _nlpf_slacked_rows(func, u, set::MOI.Interval{Float64})
    return [(MOI.Utilities.operate(-, Float64, func, u),
            MOI.LessThan(set.upper)),
        (MOI.Utilities.operate(+, Float64, func, u),
            MOI.GreaterThan(set.lower))]
end

# The slacked feasibility NLP: one nonnegative `u` relaxes every scalar
# row (bounds stay exact) and is minimized. Its solution is a
# linearization site for an infeasible combination.
# One slacked copy at a combination: bounds and binary fixes exact,
# every row relaxed by the copy's nonnegative `u`. With
# `binaries_as_parameters` the binaries are parameters at the
# combination's values instead of fixed variables.
function _add_slacked_copy(
    nlp::MOI.ModelLike,
    model::Optimizer,
    problem::_Problem,
    combination::AbstractDict;
    binaries_as_parameters::Bool = false
    )
    variable_map = Dict{MOI.VariableIndex, MOI.VariableIndex}(
        vi => _add_nlp_variable(nlp,
            binaries_as_parameters && haskey(combination, vi) ?
                (combination[vi] ? 1.0 : 0.0) : nothing)
        for vi in problem.variables)
    u = MOI.add_variable(nlp)
    MOI.add_constraint(nlp, u, MOI.GreaterThan(0.0))
    for ci in problem.variable_cis
        vi = MOI.get(model.cache, MOI.ConstraintFunction(), ci)
        haskey(combination, vi) && continue
        MOI.add_constraint(nlp, variable_map[vi],
            MOI.get(model.cache, MOI.ConstraintSet(), ci))
    end
    binaries_as_parameters || for (binary, value) in combination
        MOI.add_constraint(nlp, variable_map[binary],
            MOI.EqualTo(value ? 1.0 : 0.0))
    end
    rows = Tuple{MOI.AbstractScalarFunction, MOI.AbstractScalarSet}[]
    for ci in problem.linear_cis
        push!(rows, (MOI.get(model.cache, MOI.ConstraintFunction(), ci),
            MOI.get(model.cache, MOI.ConstraintSet(), ci)))
    end
    append!(rows, problem.nonlinear_rows)
    for disjunction in problem.disjunctions, disjunct in disjunction.disjuncts
        _disjunct_active(combination, disjunct) || continue
        append!(rows, zip(disjunct.functions, disjunct.sets))
    end
    for (func, set) in rows
        mapped = _map_to(variable_map, func)
        for (slacked, slacked_set) in _nlpf_slacked_rows(mapped, u, set)
            MOI.add_constraint(nlp, slacked, slacked_set)
        end
    end
    return variable_map, u
end

function _solve_nlpf(
    model::Optimizer,
    problem::_Problem,
    combination::AbstractDict,
    warm_start;
    time_limit::Float64 = Inf
    )
    nlp = _instantiate(model.nlp_solver)
    variable_map, u = _add_slacked_copy(nlp, model, problem, combination)
    MOI.set(nlp, MOI.ObjectiveSense(), MOI.MIN_SENSE)
    MOI.set(nlp, MOI.ObjectiveFunction{MOI.VariableIndex}(), u)
    _set_warm_start(nlp, variable_map, warm_start)
    _cap_remaining_time(nlp, time_limit)
    MOI.optimize!(nlp)
    # Use the primal only at a genuine feasible point; a solver can
    # report values at a nonfeasible/NaN primal that hurts the cut.
    _solved_and_feasible(nlp) || return nothing
    return (combination = combination,
        point = _extract_point(nlp, problem, variable_map),
        objective = Inf, feasible = false)
end
