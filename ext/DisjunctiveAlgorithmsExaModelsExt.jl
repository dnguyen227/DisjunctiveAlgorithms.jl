module DisjunctiveAlgorithmsExaModelsExt

import DisjunctiveAlgorithms as DA
import ExaModels
import MadNLP
import MathOptInterface as MOI

# ExaModels' MOI wrapper (its Optimizer, index offset and status table);
# looked up at use, since it may load after this extension
_exa_moi() = Base.get_extension(ExaModels, :ExaModelsMOI)

# One ExaModel with its MadNLP solver, built once. Each problem variable
# is a column of x or, for a binary, one of the parameter values.
struct _ExaCopy
    exa_model::Any
    madnlp_solver::Any
    column::Dict{MOI.VariableIndex, Int}
    parameter::Dict{MOI.VariableIndex, Int}
    start::Vector{Float64}
    parameter_values::Vector{Float64}
    wall_time::Float64
end

# The NLP and, with UseNLPF, its feasibility NLP
struct _ExaSubproblem
    optimality::_ExaCopy
    feasibility::Union{_ExaCopy, Nothing}
end

function DA._check_nlp_support(
    ::DA.ExaModelSubproblems,
    model::DA.Optimizer,
    problem::DA._Problem
    )
    DA._check_nlp_support(nothing, model, problem)
    wrapper = MOI.instantiate(model.nlp_solver)
    wrapper isa _exa_moi().Optimizer && wrapper.solver === MadNLP.madnlp ||
        error("`ExaModelSubproblems` needs " *
        "`ExaModels.Optimizer(MadNLP.madnlp, ...)` as the `nlp_solver`.")
    all(isempty(disjunct.functions) for disjunction in problem.disjunctions
        for disjunct in disjunction.disjuncts) || error(
        "`ExaModelSubproblems` keeps one model for every combination, so " *
        "every disjunct must be empty: write each disjunct row as a " *
        "global row gated by its indicator binary.")
    return
end

# Convert `source` (binaries as parameters) to an ExaModel and build its
# solver. ExaModel(source) copies into the wrapper exactly as the copy
# here does, whose index map places each variable.
function _exa_copy(source, variable_map, problem::DA._Problem, wrapper)
    exa_moi = _exa_moi()
    index_map = MOI.copy_to(
        exa_moi.Optimizer{Float64}(nothing; backend = wrapper.backend), source)
    exa_model = ExaModels.ExaModel(source; backend = wrapper.backend,
        prod = true)
    column = Dict{MOI.VariableIndex, Int}()
    parameter = Dict{MOI.VariableIndex, Int}()
    for vi in problem.variables
        index = index_map[variable_map[vi]].value
        if index > exa_moi.PARAMETER_INDEX_THRESHOLD
            parameter[vi] = index - exa_moi.PARAMETER_INDEX_THRESHOLD
        else
            column[vi] = index
        end
    end
    madnlp_solver = MadNLP.MadNLPSolver(exa_model; wrapper.options...)
    return _ExaCopy(exa_model, madnlp_solver, column, parameter,
        Array(exa_model.meta.x0), Array(exa_model.θ),
        madnlp_solver.opt.max_wall_time)
end

function DA._build_subproblem(
    ::DA.ExaModelSubproblems,
    model::DA.Optimizer,
    problem::DA._Problem
    )
    wrapper = MOI.instantiate(model.nlp_solver)
    nlp = MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Float64}())
    variable_map, _ = DA._add_copy(nlp, model, problem;
        binaries_as_parameters = true)
    MOI.set(nlp, MOI.ObjectiveSense(), problem.sense)
    objective = DA._map_to(variable_map, problem.objective)
    MOI.set(nlp, MOI.ObjectiveFunction{typeof(objective)}(), objective)
    optimality = _exa_copy(nlp, variable_map, problem, wrapper)
    feasibility = nothing
    if MOI.get(model, DA.UseNLPF())
        # the NLPF at an all-false combination; the binaries' values are
        # rewritten per combination as on the NLP
        nlp = MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Float64}())
        variable_map, slack = DA._add_slacked_copy(nlp, model, problem,
            Dict(binary => false for binary in problem.binaries);
            binaries_as_parameters = true)
        MOI.set(nlp, MOI.ObjectiveSense(), MOI.MIN_SENSE)
        MOI.set(nlp, MOI.ObjectiveFunction{MOI.VariableIndex}(), slack)
        feasibility = _exa_copy(nlp, variable_map, problem, wrapper)
    end
    return _ExaSubproblem(optimality, feasibility)
end

# The MUMPS pivot threshold only rises during a solve
_reset_pivot_threshold(linear_solver) = nothing
function _reset_pivot_threshold(linear_solver::MadNLP.MumpsSolver)
    linear_solver.mumps_struc.cntl = Base.setindex(
        linear_solver.mumps_struc.cntl, linear_solver.opt.mumps_pivtol, 1)
    return
end

# Return a solved MadNLPSolver to its INITIAL state, so that `solve!`
# runs `initialize!` again: x0, bounds, slacks, multipliers and scaling
# are recomputed from the model; the KKT system and the linear solver's
# analysis are reused (MadNLP internals, checked on 0.10.3 and 0.11.0)
function _reset_solver(solver)
    callback = solver.cb
    callback.obj_scale[] = 1.0
    fill!(callback.con_scale, 1.0)
    fill!(callback.jac_scale, 1.0)
    counters = solver.cnt
    for name in fieldnames(MadNLP.MadNLPCounters)
        setfield!(counters, name,
            zero(fieldtype(MadNLP.MadNLPCounters, name)))
    end
    counters.start_time = time()
    empty!(solver.filter)
    solver.del_w_last = 0.0
    solver.RR = nothing
    _reset_pivot_threshold(solver.kkt.linear_solver)
    solver.status = MadNLP.INITIAL
    return solver
end

# Point one ExaModel at a combination and a start, solve it within the
# time left, and return its MOI status and MadNLP's result
function _solve_copy(exa_copy::_ExaCopy, combination, warm_start, time_limit)
    start = copy(exa_copy.start)
    parameter_values = copy(exa_copy.parameter_values)
    if warm_start !== nothing
        for (vi, value) in warm_start
            haskey(exa_copy.column, vi) &&
                (start[exa_copy.column[vi]] = value)
        end
    end
    for (binary, value) in combination
        parameter_values[exa_copy.parameter[binary]] = value ? 1.0 : 0.0
    end
    copyto!(exa_copy.exa_model.meta.x0, start)
    copyto!(exa_copy.exa_model.θ, parameter_values)
    madnlp_solver = _reset_solver(exa_copy.madnlp_solver)
    madnlp_solver.opt.max_wall_time =
        min(exa_copy.wall_time, max(0.0, time_limit - time()))
    result = MadNLP.solve!(madnlp_solver)
    exa_moi = _exa_moi()
    status = get(exa_moi._TERMINATION_STATUS_CODES,
        exa_moi._status_symbol(result.status), MOI.OTHER_ERROR)
    return status, result
end

# The binaries' values are the combination's, not solution columns
function _point(exa_copy::_ExaCopy, result, problem::DA._Problem, combination)
    solution = Array(result.solution)
    return Dict(vi => haskey(exa_copy.column, vi) ?
        solution[exa_copy.column[vi]] : (combination[vi] ? 1.0 : 0.0)
        for vi in problem.variables)
end

function DA._solve_nlp(
    ::DA.ExaModelSubproblems,
    model::DA.Optimizer,
    problem::DA._Problem,
    sub::_ExaSubproblem,
    combination::AbstractDict,
    warm_start;
    time_limit::Float64 = Inf
    )
    status, result = _solve_copy(sub.optimality, combination, warm_start,
        time_limit)
    status == MOI.LOCALLY_SOLVED && return (combination = combination,
        point = _point(sub.optimality, result, problem, combination),
        objective = result.objective, feasible = true, status = status)
    if sub.feasibility !== nothing
        # a restoration point only from a solved NLPF, as the default
        # method's
        nlpf_status, nlpf_result = _solve_copy(sub.feasibility, combination,
            warm_start, time_limit)
        nlpf_status == MOI.LOCALLY_SOLVED && return (combination = combination,
            point = _point(sub.feasibility, nlpf_result, problem, combination),
            objective = Inf, feasible = false, status = status)
    end
    return (combination = combination, point = nothing, objective = Inf,
        feasible = false, status = status)
end

end
