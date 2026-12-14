using JuMP
import ExaModels, HiGHS, Ipopt, MadNLP

function _loa_optimizer(attrs::Pair...)
    return optimizer_with_attributes(
        () -> DA.Optimizer(Ipopt.Optimizer, HiGHS.Optimizer), attrs...)
end

# min x with x >= 2 (disjunct 1) or x >= 5 (disjunct 2). The loop
# enumerates both combinations and keeps the incumbent at 2.
function test_linear_disjunction()
    model = Model(_loa_optimizer())
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, [1, z[1], z[2], x, x] in DA.DisjunctionSet([
        [MOI.GreaterThan(2.0)], [MOI.GreaterThan(5.0)]]))
    @objective(model, Min, x)
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test primal_status(model) == MOI.FEASIBLE_POINT
    @test objective_value(model) ≈ 2.0 atol = 1e-5
    @test value(x) ≈ 2.0 atol = 1e-5
    @test value(z[1]) ≈ 1.0 atol = 1e-5
    @test value(z[2]) ≈ 0.0 atol = 1e-5
    @test occursin("LOA finished", raw_status(model))
    @test solve_time(model) > 0.0
    @test dual_status(model) == MOI.NO_SOLUTION
end

# Same instance with function constants left in the rows, as
# InfiniteOpt transcription produces: x - 7 >= -5 and x - 5 >= 0.
# The parse must shift the constants into the sets or direct solver
# wrappers reject the subproblem rows.
function test_row_function_constants()
    model = Model(_loa_optimizer())
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, [1, z[1], z[2], x - 7, x - 5] in DA.DisjunctionSet([
        [MOI.GreaterThan(-5.0)], [MOI.GreaterThan(0.0)]]))
    @objective(model, Min, x)
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test objective_value(model) ≈ 2.0 atol = 1e-5
    @test value(z[1]) ≈ 1.0 atol = 1e-5
end

# Convex quadratic objective over linear disjuncts: y >= x or
# y >= 2 - x. The optimum sits at x = 3, y = 0 in disjunct 2.
# Promoted rows reach DA as operator trees in the shapes JuMP emits:
# a bare `x * y` and a `-` node. MOI's own quadratic `convert` throws
# on both; `_demote` must not.
function test_quadratic_row_shapes()
    model = Model(_loa_optimizer())
    set_silent(model)
    @variable(model, 0 <= x <= 10, start = 1)
    @variable(model, 0 <= y <= 10, start = 1)
    @variable(model, z[1:2], Bin)
    product = NonlinearExpr(:*, Any[x, y])
    shifted = NonlinearExpr(:-, Any[NonlinearExpr(:*, Any[x, y]), 3.0])
    @constraint(model, [1, z[1], z[2], product, shifted] in
        DA.DisjunctionSet([
            [MOI.GreaterThan(4.0)], [MOI.GreaterThan(6.0)]]))
    @objective(model, Min, x + y)
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test objective_value(model) ≈ 4.0 atol = 1e-4
    @test value(z[1]) ≈ 1.0 atol = 1e-5
    @test value(x) * value(y) >= 4.0 - 1e-5
end

# min x + y over [x >= 3] v [x <= 1] and [y >= x^2 + 1] v [y >= exp(x)]
# with 0 <= x <= 4, 0 <= y <= 10: optimum 1 at (0, 1); the combination
# (x >= 3, y >= exp(x)) is infeasible because exp(3) > 10.
function _two_disjunction_test_model(attrs::Pair...)
    model = Model(_loa_optimizer(attrs...))
    set_silent(model)
    @variable(model, 0 <= x <= 4)
    @variable(model, 0 <= y <= 10)
    @variable(model, z[1:2], Bin)
    @variable(model, w[1:2], Bin)
    @constraint(model, [1, z[1], z[2], x, x] in DA.DisjunctionSet([
        [MOI.GreaterThan(3.0)], [MOI.LessThan(1.0)]]))
    @constraint(model, [1, w[1], w[2], y - x^2, y - exp(x)] in
        DA.DisjunctionSet([[MOI.GreaterThan(1.0)], [MOI.GreaterThan(0.0)]]))
    @objective(model, Min, x + y)
    return model, x, y
end

# The set-cover problem holds the indicators, their integrality, the
# exactly-one rows and the propositional rows; a row mixing continuous
# variables stays out, and LOA still reaches the optimum from it.
function test_set_cover_model()
    model, x, y = _two_disjunction_test_model()
    z, w = model[:z], model[:w]
    @constraint(model, z[1] + w[1] >= 1)
    @constraint(model, x + z[1] <= 10)
    optimize!(model)
    @test objective_value(model) ≈ 1.0 atol = 1e-4
    optimizer = unsafe_backend(model)
    problem = DA._build_problem(optimizer)
    set_cover = DA._build_set_cover(optimizer, problem)
    cover = set_cover.model
    @test MOI.get(cover, MOI.NumberOfVariables()) == 4
    @test MOI.get(cover, MOI.NumberOfConstraints{MOI.VariableIndex,
        MOI.ZeroOne}()) == 4
    affine = MOI.ScalarAffineFunction{Float64}
    @test MOI.get(cover, MOI.NumberOfConstraints{affine,
        MOI.EqualTo{Float64}}()) == 2
    @test MOI.get(cover, MOI.NumberOfConstraints{affine,
        MOI.GreaterThan{Float64}}()) == 1
    @test MOI.get(cover, MOI.NumberOfConstraints{affine,
        MOI.LessThan{Float64}}()) == 0
    combination = Dict(JuMP.index(z[1]) => true, JuMP.index(z[2]) => false,
        JuMP.index(w[1]) => true, JuMP.index(w[2]) => false)
    DA._avoid_combination(set_cover, combination)
    @test MOI.get(cover, MOI.NumberOfConstraints{affine,
        MOI.GreaterThan{Float64}}()) == 2
end

# every combination that activates exactly one disjunct per disjunction
function _all_combinations(problem::DA._Problem)
    choices = Iterators.product((disjunction.disjuncts
        for disjunction in problem.disjunctions)...)
    return map(vec(collect(choices))) do active
        combination = Dict{MOI.VariableIndex, Bool}()
        for disjunction in problem.disjunctions,
                disjunct in disjunction.disjuncts
            combination[disjunct.binary] = disjunct in active ?
                disjunct.active_value : !disjunct.active_value
        end
        return combination
    end
end

# min x + y over [x >= 3] v [x <= 1] with y >= exp(x), 0 <= x <= 4 and
# 0 <= y <= 10, the disjuncts empty and their rows global, gated by the
# binaries (big-M 3): optimum 1 at (0, 1); x >= 3 needs exp(3) > 10.
function _gated_test_model(nlp_solver, attrs::Pair...)
    model = Model(optimizer_with_attributes(
        () -> DA.Optimizer(nlp_solver, HiGHS.Optimizer), attrs...))
    set_silent(model)
    @variable(model, 0 <= x <= 4)
    @variable(model, 0 <= y <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, [1, z[1], z[2]] in DA.DisjunctionSet(
        [MOI.AbstractScalarSet[], MOI.AbstractScalarSet[]]))
    @constraint(model, x >= 3 - 3 * (1 - z[1]))
    @constraint(model, x <= 1 + 3 * (1 - z[2]))
    @constraint(model, y >= exp(x))
    @objective(model, Min, x + y)
    return model, x, y
end

_exa_nlp_solver() =
    ExaModels.Optimizer(MadNLP.madnlp; print_level = MadNLP.ERROR)

# One ExaModel serves every combination with the results of the default
# method (which rebuilds through the ExaModels.Optimizer wrapper), and
# LOA reaches the optimum on it
function test_exa_model_subproblems()
    method = DA.ExaModelSubproblems()
    model, x, y = _gated_test_model(_exa_nlp_solver,
        DA.SubproblemMethod() => method)
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test objective_value(model) ≈ 1.0 atol = 1e-4
    @test value(x) ≈ 0.0 atol = 1e-4
    @test value(y) ≈ 1.0 atol = 1e-4
    optimizer = unsafe_backend(model)
    problem = DA._build_problem(optimizer)
    sub = DA.build_subproblem(method, optimizer, problem)
    reference = DA.build_subproblem(nothing, optimizer, problem)
    combinations = _all_combinations(problem)
    results = DA._solve_nlps(method, optimizer, problem, sub, combinations,
        nothing)
    expected = DA._solve_nlps(nothing, optimizer, problem, reference,
        combinations, nothing)
    @test count(r -> r.feasible, results) == 1
    @test sub.feasibility !== nothing
    for (r, e) in zip(results, expected)
        @test r.feasible == e.feasible
        @test r.status == e.status
        # the reused NLPF gives a restoration point when the default does
        @test (r.point === nothing) == (e.point === nothing)
        r.feasible || continue
        @test r.objective ≈ e.objective atol = 1e-5
        for (vi, value) in e.point
            @test r.point[vi] ≈ value atol = 1e-4
        end
    end
end

# Rows inside a disjunct, or an nlp_solver that is not an
# ExaModels.Optimizer, are refused before the loop
function test_exa_model_subproblems_errors()
    method = DA.SubproblemMethod() => DA.ExaModelSubproblems()
    model = Model(optimizer_with_attributes(
        () -> DA.Optimizer(_exa_nlp_solver, HiGHS.Optimizer), method))
    set_silent(model)
    @variable(model, 0 <= x <= 4)
    @variable(model, z[1:2], Bin)
    @constraint(model, [1, z[1], z[2], x, x] in DA.DisjunctionSet([
        [MOI.GreaterThan(3.0)], [MOI.LessThan(1.0)]]))
    @objective(model, Min, x)
    @test_throws ErrorException optimize!(model)
    model, _, _ = _gated_test_model(Ipopt.Optimizer, method)
    @test_throws ErrorException optimize!(model)
end

# Any solver function works: one that is not `MadNLP.madnlp` itself is
# called afresh per combination, with the results of the default method;
# `MadNLP.madnlp` gets a kept MadNLP solver
function test_exa_model_subproblems_any_solver()
    method = DA.ExaModelSubproblems()
    wrapped_madnlp = () -> ExaModels.Optimizer(
        (nlp; options...) -> MadNLP.madnlp(nlp; options...);
        print_level = MadNLP.ERROR)
    model, x, y = _gated_test_model(wrapped_madnlp,
        DA.SubproblemMethod() => method)
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test objective_value(model) ≈ 1.0 atol = 1e-4
    optimizer = unsafe_backend(model)
    problem = DA._build_problem(optimizer)
    sub = DA.build_subproblem(method, optimizer, problem)
    @test sub.madnlp === nothing
    @test sub.optimality.madnlp_solver === nothing
    reference = DA.build_subproblem(nothing, optimizer, problem)
    combinations = _all_combinations(problem)
    results = DA._solve_nlps(method, optimizer, problem, sub, combinations,
        nothing)
    expected = DA._solve_nlps(nothing, optimizer, problem, reference,
        combinations, nothing)
    for (r, e) in zip(results, expected)
        @test r.feasible == e.feasible
        @test r.status == e.status
        r.feasible && @test r.objective ≈ e.objective atol = 1e-5
    end
    model, _, _ = _gated_test_model(_exa_nlp_solver,
        DA.SubproblemMethod() => method)
    optimize!(model)
    optimizer = unsafe_backend(model)
    sub = DA.build_subproblem(method, optimizer,
        DA._build_problem(optimizer))
    @test sub.madnlp === parentmodule(MadNLP.madnlp)
    @test sub.optimality.madnlp_solver isa MadNLP.MadNLPSolver
end

# The kept solver's results do not depend on the order of the
# combinations, and the remaining time bounds each solve
function test_exa_model_subproblems_restart()
    method = DA.ExaModelSubproblems()
    model, _, _ = _gated_test_model(_exa_nlp_solver,
        DA.SubproblemMethod() => method)
    optimize!(model)
    optimizer = unsafe_backend(model)
    problem = DA._build_problem(optimizer)
    sub = DA.build_subproblem(method, optimizer, problem)
    combinations = _all_combinations(problem)
    forward = DA._solve_nlps(method, optimizer, problem, sub, combinations,
        nothing)
    backward = reverse(DA._solve_nlps(method, optimizer, problem, sub,
        reverse(combinations), nothing))
    for (f, b) in zip(forward, backward)
        @test f.status == b.status
        @test f.feasible == b.feasible
        f.feasible && @test f.objective == b.objective
    end
    solved = forward[findfirst(r -> r.feasible, forward)]
    timed_out = DA.solve_nlp(method, optimizer, problem, sub,
        solved.combination, nothing; time_limit = time() - 1.0)
    @test !timed_out.feasible
    @test timed_out.status != MOI.LOCALLY_SOLVED
    again = DA.solve_nlp(method, optimizer, problem, sub,
        solved.combination, nothing)
    @test again.feasible
    @test again.objective == solved.objective
end

# Each penalized slack only adds its own coefficient to the master's
# objective; the solver's objective stays equal to `oa_objective`.
function test_penalized_slack_objective()
    model, _, _ = _two_disjunction_test_model()
    optimize!(model)
    optimizer = unsafe_backend(model)
    problem = DA._build_problem(optimizer)
    master = DA._build_master(optimizer, problem)
    slacks = [DA._add_penalized_slack(master, optimizer, sign)
        for sign in (1, 1, -1)]
    attr = MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}}()
    solver_objective = MOI.Utilities.canonical(MOI.get(master.model, attr))
    @test solver_objective ≈ MOI.Utilities.canonical(master.oa_objective)
    penalty = MOI.get(optimizer, DA.OASlack())
    coefficients = Dict(term.variable => term.coefficient
        for term in solver_objective.terms)
    @test coefficients[master.alpha_oa] == 1.0
    @test [coefficients[slack] for slack in slacks] ==
        [penalty, penalty, -penalty]
end

# Two combinations per master solve through the no-good re-solve path
# (HiGHS has no solution pool); same optimum, fewer master solves than
# NLP solves.
function test_multi_generation_cuts()
    model, x, y = _two_disjunction_test_model(DA.MultiGenerationSize() => 2)
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test objective_value(model) ≈ 1.0 atol = 1e-4
    @test value(x) ≈ 0.0 atol = 1e-4
    optimizer = unsafe_backend(model)
    @test MOI.get(optimizer, DA.NLPSolveCount()) >= 2
    @test MOI.get(optimizer, DA.MasterSolveCount()) >= 1
    @test MOI.get(model, DA.NLPSolveCount()) ==
        MOI.get(optimizer, DA.NLPSolveCount())
    @test 0 <= MOI.get(model, DA.NLPInfeasibleCount()) <=
        MOI.get(model, DA.NLPSolveCount())
    master_time = MOI.get(model, DA.MasterSolveTime())
    nlp_time = MOI.get(model, DA.NLPSolveTime())
    @test master_time > 0 && nlp_time > 0
    @test master_time + nlp_time <= MOI.get(model, MOI.SolveTimeSec())
    @test_throws ErrorException MOI.set(DA.LOA(), DA.MultiGenerationSize(), 0)
    @test_throws ErrorException MOI.set(DA.LOA(), DA.MultiGenerationSize(),
        1.5)
end

# Every source reaches the optimum through a three-per-master loop, and
# the neighborhood of a proposal on the 2 x 2 model is its two flips.
function test_combination_sources()
    for source in (DA.Neighborhood(), DA.Neighborhood(around = :incumbent),
            DA.LPRounding(seed = 1), DA.RandomCombinations(seed = 1),
            DA.CutoffResolve(tolerance = 0.5))
        model, x, y = _two_disjunction_test_model(DA.MultiGenerationSize() => 3,
            DA.CombinationSource() => source)
        optimize!(model)
        @test termination_status(model) == MOI.LOCALLY_SOLVED
        @test objective_value(model) ≈ 1.0 atol = 1e-4
        @test value(x) ≈ 0.0 atol = 1e-4
    end
    model, _, _ = _two_disjunction_test_model()
    optimize!(model)
    optimizer = unsafe_backend(model)
    problem = DA._build_problem(optimizer)
    master = DA._build_master(optimizer, problem)
    proposal = _all_combinations(problem)[1]
    neighbors, excluded = DA._candidate_combinations(DA.Neighborhood(),
        optimizer, problem, master, proposal, nothing, 10, Inf)
    @test !excluded
    @test length(neighbors) == 2
    @test all(n != proposal for n in neighbors)
    @test all(count(n[b] != proposal[b] for b in keys(proposal)) == 2
        for n in neighbors)
    two, _ = DA._candidate_combinations(DA.Neighborhood(), optimizer,
        problem, master, proposal, nothing, 1, Inf)
    @test length(two) == 1
    @test_throws ErrorException DA.Neighborhood(around = :elsewhere)
    @test_throws ErrorException DA.CutoffResolve(tolerance = -1)
end

function test_quadratic_objective()
    model = Model(_loa_optimizer())
    set_silent(model)
    @variable(model, 0 <= x <= 4)
    @variable(model, 0 <= y <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, [1, z[1], z[2], y - x, y - (2 - x)] in
        DA.DisjunctionSet([
            [MOI.GreaterThan(0.0)], [MOI.GreaterThan(0.0)]]))
    @objective(model, Min, (x - 3)^2 + y)
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test objective_value(model) ≈ 0.0 atol = 1e-5
    @test value(z[2]) ≈ 1.0 atol = 1e-5
    @test value(x) ≈ 3.0 atol = 1e-4
    @test value(y) ≈ 0.0 atol = 1e-5
    # exhaustion path: the bound is the last master's, still valid
    @test objective_bound(model) <= objective_value(model) + 1e-6
    @test !isnan(relative_gap(model))
end

# max x with (x <= 3) or (x <= 7): port of DP.jl test_loa_solve_simple.
function test_max_sense_linear()
    model = Model(_loa_optimizer())
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, [1, z[1], z[2], x, x] in DA.DisjunctionSet([
        [MOI.LessThan(3.0)], [MOI.LessThan(7.0)]]))
    @objective(model, Max, x)
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test objective_value(model) ≈ 7.0 atol = 1e-4
    @test value(z[2]) ≈ 1.0 atol = 1e-5
end

# The master bounds only unvisited combinations, so once the optimum is
# visited its value can fall below the incumbent; the reported bound
# is the better of the two and the gap is never negative.
function test_bound_not_worse_than_incumbent()
    model = Model(_loa_optimizer())
    set_silent(model)
    @variable(model, 0 <= x[1:2] <= 9)
    @variable(model, b[1:2], Bin)
    for i in 1:2
        @constraint(model, [1, b[i], 1 - b[i], x[i], x[i]] in
            DA.DisjunctionSet([[MOI.LessThan(2.0)], [MOI.GreaterThan(8.0)]]))
    end
    @objective(model, Max, sum(x))
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test objective_value(model) ≈ 18.0 atol = 1e-4
    @test objective_bound(model) >= objective_value(model) - 1e-6
    @test relative_gap(model) >= 0.0
end

# Two disjunctions: port of DP.jl test_loa_solve_two_disjunctions.
function test_two_disjunctions()
    model = Model(_loa_optimizer())
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, 0 <= w <= 10)
    @variable(model, zx[1:2], Bin)
    @variable(model, zw[1:2], Bin)
    @constraint(model, [1, zx[1], zx[2], x, x] in DA.DisjunctionSet([
        [MOI.LessThan(3.0)], [MOI.LessThan(7.0)]]))
    @constraint(model, [1, zw[1], zw[2], w, w] in DA.DisjunctionSet([
        [MOI.LessThan(2.0)], [MOI.LessThan(5.0)]]))
    @objective(model, Max, x + w)
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test objective_value(model) ≈ 12.0 atol = 1e-4
end

# Nonlinear global x^2 <= 25 binds before the chosen disjunct: port of
# DP.jl test_loa_nonlinear_global (no Juniper needed - the layer's NLP
# has its binaries fixed).
function test_nonlinear_global()
    model = Model(_loa_optimizer())
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, x^2 <= 25)
    @constraint(model, [1, z[1], z[2], x, x] in DA.DisjunctionSet([
        [MOI.LessThan(3.0)], [MOI.LessThan(8.0)]]))
    @objective(model, Max, x)
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test objective_value(model) ≈ 5.0 atol = 1e-3
    @test value(z[2]) ≈ 1.0 atol = 1e-5
    @test isfinite(relative_gap(model))
end

# Nonlinear global equality: one seed combination is NLP-infeasible, so
# the NLPF path supplies the linearization site. Port of DP.jl
# test_loa_nonlinear_equality_global.
function test_nonlinear_equality_global()
    model = Model(_loa_optimizer())
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, x^2 == 25)
    @constraint(model, [1, z[1], z[2], x, x] in DA.DisjunctionSet([
        [MOI.LessThan(3.0)], [MOI.LessThan(8.0)]]))
    @objective(model, Max, x)
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test objective_value(model) ≈ 5.0 atol = 1e-3
    @test value(x) ≈ 5.0 atol = 1e-3
    @test value(z[2]) ≈ 1.0 atol = 1e-5
end

# Nonlinear equality inside a disjunct: set covering must activate it
# and the cut emits both gated directions. Port of DP.jl
# test_loa_nonlinear_equality_disjunct.
function test_nonlinear_equality_disjunct()
    model = Model(_loa_optimizer())
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, [1, 1.0z[1], 1.0z[2], 1.0x, x^2] in
        DA.DisjunctionSet([[MOI.LessThan(3.0)], [MOI.EqualTo(64.0)]]))
    @objective(model, Max, x)
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test objective_value(model) ≈ 8.0 atol = 1e-3
    @test value(z[2]) ≈ 1.0 atol = 1e-5
    # deterministic gap convergence: set covering visits the nonlinear
    # disjunct first, then the master proves the other is worse
    @test occursin("converged", raw_status(model))
    @test relative_gap(model) <= 1e-5
end

# Nonlinear Interval row inside a disjunct: port of DP.jl
# test_loa_nonlinear_interval_disjunct.
function test_nonlinear_interval_disjunct()
    model = Model(_loa_optimizer())
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, [1, 1.0z[1], 1.0z[2], 1.0x, x^2] in
        DA.DisjunctionSet([
            [MOI.LessThan(3.0)], [MOI.Interval(36.0, 64.0)]]))
    @objective(model, Max, x)
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test objective_value(model) ≈ 8.0 atol = 1e-3
    @test value(z[2]) ≈ 1.0 atol = 1e-5
end

# A single binary drives both disjuncts through its complement: port of
# DP.jl test_loa_complement_indicator_nonlinear_disjunct.
function test_complement_indicator()
    model = Model(_loa_optimizer())
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, z, Bin)
    @constraint(model, [1, 1.0z, 1 - z, 1.0x, x^2] in
        DA.DisjunctionSet([[MOI.LessThan(3.0)], [MOI.EqualTo(64.0)]]))
    @objective(model, Max, x)
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test objective_value(model) ≈ 8.0 atol = 1e-3
    @test value(z) ≈ 0.0 atol = 1e-5
end

# `UseNLPF() => false` still solves by enumeration when the seeds
# are feasible.
function test_nlpf_disabled()
    model = Model(_loa_optimizer(DA.UseNLPF() => false))
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, [1, 1.0z[1], 1.0z[2], 1.0x, x^2] in
        DA.DisjunctionSet([[MOI.LessThan(3.0)], [MOI.EqualTo(64.0)]]))
    @objective(model, Max, x)
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test objective_value(model) ≈ 8.0 atol = 1e-3
end

# Big-M master gating solves the same instances as indicator gating
# (interval split included).
function test_bigm_master_reformulation()
    model = Model(_loa_optimizer(DA.MasterReformulation() => "bigm",
        DA.M_Value() => 100.0))
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, [1, 1.0z[1], 1.0z[2], 1.0x, 1.0x] in
        DA.DisjunctionSet([
            [MOI.LessThan(2.0)], [MOI.Interval(3.0, 7.0)]]))
    @objective(model, Max, x)
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test objective_value(model) ≈ 7.0 atol = 1e-4
end

# Integer-typed attribute values convert on set, including the Bool
# `UseNLPF` on the infeasible-seed path.
function test_integer_options()
    model = Model(_loa_optimizer(DA.UseNLPF() => 0, DA.M_Value() => 10^9,
        MOI.TimeLimitSec() => 3600))
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, [1, 1.0z[1], 1.0z[2], 1.0x, x^2] in
        DA.DisjunctionSet([[MOI.LessThan(3.0)], [MOI.EqualTo(64.0)]]))
    @objective(model, Max, x)
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test objective_value(model) ≈ 8.0 atol = 1e-3
end

# A binary that is not a disjunction indicator keeps its integrality
# in the subproblem, which the nlp_solver must then handle (HiGHS
# both roles here since the model is linear).
function test_non_indicator_binary()
    factory = () -> DA.Optimizer(HiGHS.Optimizer)
    model = Model(factory)
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    @variable(model, w, Bin)
    @constraint(model, 1.0x + w <= 8)
    @constraint(model, [1, z[1], z[2], x, x] in DA.DisjunctionSet([
        [MOI.LessThan(3.0)], [MOI.LessThan(7.0)]]))
    @objective(model, Max, x)
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test objective_value(model) ≈ 7.0 atol = 1e-5
end

# Globally infeasible model: the master is infeasible before any
# incumbent exists.
function test_infeasible_no_incumbent()
    model = Model(_loa_optimizer())
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, 1.0x >= 20)
    @constraint(model, [1, z[1], z[2], x, x] in DA.DisjunctionSet([
        [MOI.LessThan(3.0)], [MOI.LessThan(7.0)]]))
    @objective(model, Min, x)
    optimize!(model)
    @test termination_status(model) == MOI.INFEASIBLE
    @test primal_status(model) == MOI.NO_SOLUTION
    @test result_count(model) == 0
end

# A zero time limit exits before any solve.
function test_time_limit()
    model = Model(_loa_optimizer(MOI.TimeLimitSec() => 0.0))
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, [1, z[1], z[2], x, x] in DA.DisjunctionSet([
        [MOI.LessThan(3.0)], [MOI.LessThan(7.0)]]))
    @objective(model, Min, x)
    optimize!(model)
    @test termination_status(model) == MOI.TIME_LIMIT
    @test result_count(model) == 0
end

# Nonconvex objective: the OA bound is no certificate, so the layer
# must never report OPTIMAL and the raw status carries the gap record.
function test_nonconvex_never_optimal()
    model = Model(_loa_optimizer())
    set_silent(model)
    @variable(model, 0 <= x <= 2)
    @variable(model, z[1:2], Bin)
    @constraint(model, [1, 1.0z[1], 1.0z[2], 1.0x, 1.0x] in
        DA.DisjunctionSet([[MOI.LessThan(1.0)], [MOI.LessThan(2.0)]]))
    @objective(model, Min, -x^2)
    optimize!(model)
    @test termination_status(model) != MOI.OPTIMAL
    @test termination_status(model) in
        (MOI.LOCALLY_SOLVED, MOI.ITERATION_LIMIT, MOI.TIME_LIMIT)
    @test primal_status(model) == MOI.FEASIBLE_POINT
    @test occursin("LOA finished", raw_status(model))
end

# A feasibility model (no objective) minimizes a constant zero.
function test_feasibility_sense()
    model = Model(_loa_optimizer())
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    set_start_value(x, 6.0)
    @constraint(model, [1, z[1], z[2], x, x] in DA.DisjunctionSet([
        [MOI.GreaterThan(5.0)], [MOI.LessThan(1.0)]]))
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test primal_status(model) == MOI.FEASIBLE_POINT
    @test value(x) >= 5.0 - 1e-6 || value(x) <= 1.0 + 1e-6
end

# A linear Interval disjunct row reaches the master as two one-sided
# indicator constraints (Indicator{A}(Interval) has no MILP bridge).
function test_linear_interval_disjunct()
    model = Model(_loa_optimizer())
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, [1, 1.0z[1], 1.0z[2], 1.0x, 1.0x] in
        DA.DisjunctionSet([
            [MOI.LessThan(2.0)], [MOI.Interval(3.0, 7.0)]]))
    @objective(model, Max, x)
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test objective_value(model) ≈ 7.0 atol = 1e-4
    @test value(z[2]) ≈ 1.0 atol = 1e-5
end

# A second solve on the same optimizer must not leak the first solve's
# bound, gap, or incumbent.
function test_reoptimize_resets_results()
    model = Model(_loa_optimizer())
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, [1, z[1], z[2], x, x] in DA.DisjunctionSet([
        [MOI.GreaterThan(2.0)], [MOI.GreaterThan(5.0)]]))
    @objective(model, Min, x)
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test objective_value(model) ≈ 2.0 atol = 1e-5
    @constraint(model, 1.0x >= 20)
    optimize!(model)
    @test termination_status(model) == MOI.INFEASIBLE
    @test result_count(model) == 0
    @test objective_bound(model) == -Inf
    @test isnan(relative_gap(model))
end

# An unsupported constraint type is rewritten by the JuMP bridge layer
# into supported rows instead of erroring inside the solve.
function test_bridged_vector_constraint()
    model = Model(_loa_optimizer())
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, [1.0x - 5.0] in MOI.Nonnegatives(1))
    @constraint(model, [1, z[1], z[2], x, x] in DA.DisjunctionSet([
        [MOI.LessThan(3.0)], [MOI.LessThan(7.0)]]))
    @objective(model, Min, x)
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test objective_value(model) ≈ 5.0 atol = 1e-4
    @test value(z[2]) ≈ 1.0 atol = 1e-5
end

# Genuinely nonlinear (non-quadratic) global rows stay
# `ScalarNonlinearFunction`s through demotion and the linearizer walks
# their argument trees (variable and affine arguments).
function test_nonlinear_exp_global()
    model = Model(_loa_optimizer())
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, exp(x) <= exp(5.0))
    @constraint(model, exp(x + 1.0) <= exp(6.5))
    @constraint(model, [1, z[1], z[2], x, x] in DA.DisjunctionSet([
        [MOI.LessThan(3.0)], [MOI.LessThan(8.0)]]))
    @objective(model, Max, x)
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test objective_value(model) ≈ 5.0 atol = 1e-3
    @test value(z[2]) ≈ 1.0 atol = 1e-5
end

# `UseNLPF() => false` with an infeasible combination: the solve
# keeps only the no-good cut and still finishes from the other
# disjunct.
function test_nlpf_disabled_infeasible_combination()
    model = Model(_loa_optimizer(DA.UseNLPF() => false))
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, 1.0x >= 5)
    @constraint(model, [1, 1.0z[1], 1.0z[2], x^2, x^2] in
        DA.DisjunctionSet([[MOI.LessThan(9.0)], [MOI.LessThan(64.0)]]))
    @objective(model, Min, x)
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test objective_value(model) ≈ 5.0 atol = 1e-3
    @test value(z[2]) ≈ 1.0 atol = 1e-5
end

# The NLPF slacks GreaterThan rows and copies the global linear rows
# when restoring an infeasible combination.
function test_nlpf_slacked_rows()
    model = Model(_loa_optimizer())
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, 1.0x >= 4)
    @constraint(model, x^2 >= 25)
    @constraint(model, [1, 1.0z[1], 1.0z[2], x^2, x^2] in
        DA.DisjunctionSet([[MOI.LessThan(9.0)], [MOI.LessThan(64.0)]]))
    @objective(model, Min, x)
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test objective_value(model) ≈ 5.0 atol = 1e-3
    @test value(z[2]) ≈ 1.0 atol = 1e-5
end

# A quadratic-typed global row with no quadratic terms demotes to
# affine and lands in the master directly.
function test_demoted_affine_global()
    model = Model(_loa_optimizer())
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, zero(QuadExpr) + 1.0x <= 6)
    @constraint(model, [1, z[1], z[2], x, x] in DA.DisjunctionSet([
        [MOI.LessThan(3.0)], [MOI.LessThan(8.0)]]))
    @objective(model, Max, x)
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test objective_value(model) ≈ 6.0 atol = 1e-4
end

# An all-variable disjunction arrives as `VectorOfVariables`; its raw
# variable rows are promoted to affine rows rather than bounds.
function test_vector_of_variables_disjunction()
    model = Model(_loa_optimizer())
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, zout[1:2], Bin)
    @variable(model, zin[1:2], Bin)
    @constraint(model, [1, zout[1], zout[2], x] in DA.DisjunctionSet([
        [MOI.LessThan(2.0)], MOI.AbstractScalarSet[]]))
    @constraint(model, [zout[2], zin[1], zin[2], x, x] in
        DA.DisjunctionSet([[MOI.LessThan(5.0)], [MOI.LessThan(8.0)]]))
    @objective(model, Max, x)
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test objective_value(model) ≈ 8.0 atol = 1e-4
    @test value(zout[2]) ≈ 1.0 atol = 1e-5
    @test value(zin[2]) ≈ 1.0 atol = 1e-5
end

# `SetCoverProblem() => MasterCover()` covers from the full master: on
# a problem whose linear rows rule out most combinations (x + y >= 12
# with x in a disjunct), the logic-only cover draws a combination whose
# NLP is infeasible, while the master cover lands on a feasible one and
# the run ends with the same incumbent.
function test_set_cover_problem_master()
    for cover in (DA.LogicOnlyCover(), DA.MasterCover())
        model = Model(_loa_optimizer(DA.SetCoverProblem() => cover))
        set_silent(model)
        @variable(model, 0 <= x <= 10)
        @variable(model, 0 <= y <= 10)
        @variable(model, z[1:2], Bin)
        @constraint(model, [1, z[1], z[2], x, x] in DA.DisjunctionSet([
            [MOI.LessThan(1.0)], [MOI.GreaterThan(4.0)]]))
        @constraint(model, x + y >= 12)
        @objective(model, Min, x^2 + y)
        optimize!(model)
        @test termination_status(model) == MOI.LOCALLY_SOLVED
        @test objective_value(model) ≈ 24.0 atol = 1e-4
        @test value(z[2]) ≈ 1.0 atol = 1e-5
        infeasible = MOI.get(unsafe_backend(model), DA.NLPInfeasibleCount())
        cover isa DA.MasterCover && @test infeasible == 0
    end
    @test_throws ErrorException Model(_loa_optimizer(
        DA.SetCoverProblem() => "master"))
end

# Zero iteration budgets exit before any solve, without an incumbent.
function test_iteration_limit_no_incumbent()
    model = Model(_loa_optimizer(DA.SetCoverIterationLimit() => 0,
        DA.NumIterationLimit() => 0))
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, [1, z[1], z[2], x, x] in DA.DisjunctionSet([
        [MOI.LessThan(3.0)], [MOI.LessThan(7.0)]]))
    @objective(model, Min, x)
    optimize!(model)
    @test termination_status(model) == MOI.ITERATION_LIMIT
    @test result_count(model) == 0
end

# `NumIterationLimit() => 0` keeps the set-covering incumbent but
# produces no master bound.
function test_iteration_limit_with_incumbent()
    model = Model(_loa_optimizer(DA.NumIterationLimit() => 0))
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, [1, z[1], z[2], x, x] in DA.DisjunctionSet([
        [MOI.GreaterThan(2.0)], [MOI.GreaterThan(5.0)]]))
    @objective(model, Min, x)
    optimize!(model)
    @test termination_status(model) == MOI.ITERATION_LIMIT
    @test primal_status(model) == MOI.FEASIBLE_POINT
    @test occursin("limit hit", raw_status(model))
    @test occursin("no bound", raw_status(model))
    @test objective_bound(model) == -Inf
end

# An unbounded master (no OA cuts yet bound alpha_oa under a nonlinear
# objective) surfaces its status instead of looping. Solvers report it
# as INFEASIBLE_OR_UNBOUNDED as often as DUAL_INFEASIBLE.
function test_master_abnormal_status()
    model = Model(_loa_optimizer(DA.SetCoverIterationLimit() => 0))
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, [1, z[1], z[2], x, x] in DA.DisjunctionSet([
        [MOI.LessThan(3.0)], [MOI.LessThan(7.0)]]))
    @objective(model, Min, x^2)
    optimize!(model)
    @test termination_status(model) == MOI.OTHER_LIMIT
    @test result_count(model) == 0
    @test occursin("unbounded or infeasible", raw_status(model))
end

# A linear objective bounds alpha_oa exactly, so the master is bounded
# before any NLP point: the same instance with `Min x` solves even with
# set covering off.
function test_linear_objective_bounds_master()
    model = Model(_loa_optimizer(DA.SetCoverIterationLimit() => 0))
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, [1, z[1], z[2], x, x] in DA.DisjunctionSet([
        [MOI.LessThan(3.0)], [MOI.LessThan(7.0)]]))
    @objective(model, Min, x)
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test objective_value(model) ≈ 0.0 atol = 1e-5
    @test objective_bound(model) ≈ 0.0 atol = 1e-5
end

# Complementarity pairs [v == 0] or [y == c]: the all-second-disjunct
# combination asks y == 0 and y == 6 at once. The NLPF relaxes the
# equalities on both sides, so that combination still yields a point
# and an objective cut; with exact equalities the master stays
# unbounded under the quadratic objective.
function test_equality_disjunct_infeasible_combination()
    model = Model(_loa_optimizer())
    set_silent(model)
    @variable(model, 0 <= y <= 6)
    @variable(model, -1 <= v[1:2] <= 0)
    @variable(model, b[1:2], Bin)
    equalities = [[MOI.EqualTo(0.0)], [MOI.EqualTo(0.0)]]
    @constraint(model, [1, b[1], 1 - b[1], v[1], y] in
        DA.DisjunctionSet(equalities))
    @constraint(model, [1, b[2], 1 - b[2], v[2], y - 6] in
        DA.DisjunctionSet(equalities))
    @objective(model, Min, (y - 2)^2 + v[1] + v[2])
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test objective_value(model) ≈ 0.0 atol = 1e-4
    @test value(y) ≈ 2.0 atol = 1e-3
end

# An unbounded NLP restriction proves the model unbounded: the solve
# reports `DUAL_INFEASIBLE` instead of an infeasibility or limit
# status.
function test_unbounded_model()
    factory = optimizer_with_attributes(
        () -> DA.Optimizer(HiGHS.Optimizer, HiGHS.Optimizer),
        DA.MasterReformulation() => "bigm")
    model = Model(factory)
    set_silent(model)
    @variable(model, x >= 0)
    @variable(model, z[1:2], Bin)
    @constraint(model, [1, z[1], z[2], x, x] in DA.DisjunctionSet([
        [MOI.GreaterThan(2.0)], [MOI.GreaterThan(5.0)]]))
    @objective(model, Max, x)
    optimize!(model)
    @test termination_status(model) == MOI.DUAL_INFEASIBLE
    @test result_count(model) == 0
    @test occursin("unbounded", raw_status(model))
end

# An NLP failure without an infeasibility certificate leaves its
# combination unresolved. Both disjuncts are nonlinear so the cover
# pass must visit both combinations: the first solves and gives the
# incumbent, the second fails with `NUMERICAL_ERROR`, and exhaustion
# must not claim local optimality over all combinations.
function test_nlp_failure_unresolved()
    factory = () -> DA.Optimizer(
        () -> MockSolver(Ipopt.Optimizer;
            fail_from = 2, fail_status = MOI.NUMERICAL_ERROR),
        HiGHS.Optimizer)
    model = Model(factory)
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, [1, z[1], z[2], x^2, x^2] in DA.DisjunctionSet([
        [MOI.GreaterThan(4.0)], [MOI.GreaterThan(25.0)]]))
    @objective(model, Min, x)
    optimize!(model)
    @test termination_status(model) == MOI.OTHER_LIMIT
    @test primal_status(model) == MOI.FEASIBLE_POINT
    @test occursin("1 unresolved", raw_status(model))
end

# Every NLP fails without a certificate: the master exhausts the
# combinations, but with no incumbent that is not an infeasibility
# proof.
function test_nlp_failure_no_incumbent()
    factory = () -> DA.Optimizer(
        () -> MockSolver(Ipopt.Optimizer;
            fail_from = 1, fail_status = MOI.NUMERICAL_ERROR),
        HiGHS.Optimizer)
    model = Model(factory)
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, [1, z[1], z[2], x^2, x^2] in DA.DisjunctionSet([
        [MOI.GreaterThan(4.0)], [MOI.GreaterThan(25.0)]]))
    @objective(model, Min, x)
    optimize!(model)
    @test termination_status(model) == MOI.OTHER_LIMIT
    @test primal_status(model) == MOI.NO_SOLUTION
    @test occursin("2 combination(s) failed", raw_status(model))
end

# A run that is not silent logs one progress record per NLP solve.
function test_progress_log()
    model = Model(_loa_optimizer())
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, [1, z[1], z[2], x, x] in DA.DisjunctionSet([
        [MOI.GreaterThan(2.0)], [MOI.GreaterThan(5.0)]]))
    @objective(model, Min, x)
    @test_logs (:info, r"LOA progress") match_mode = :any optimize!(model)
    @test objective_value(model) ≈ 2.0 atol = 1e-5
end

# Bad attribute values fail at set time, not mid-solve.
function test_attribute_validation()
    algorithm = DA.LOA()
    @test_throws ErrorException MOI.set(algorithm, DA.OASlack(), 0.0)
    @test_throws ErrorException MOI.set(algorithm, DA.OASlack(), -1.0)
    @test_throws ErrorException MOI.set(algorithm,
        DA.MasterReformulation(), "hull")
    MOI.set(algorithm, DA.OASlack(), 5.0)
    @test MOI.get(algorithm, DA.OASlack()) == 5.0
    MOI.set(algorithm, DA.MasterReformulation(), "bigm")
    @test MOI.get(algorithm, DA.MasterReformulation()) == "bigm"
end

# A genuinely nonlinear indicator row gets the curated error, not a
# raw conversion failure.
function test_nonlinear_indicator_error()
    model = Model(_loa_optimizer())
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, [1, z[1] * z[2], z[2], x, x] in DA.DisjunctionSet([
        [MOI.GreaterThan(2.0)], [MOI.GreaterThan(5.0)]]))
    @objective(model, Min, x)
    err = try
        optimize!(model)
        nothing
    catch e
        e
    end
    @test err isa ErrorException
    @test occursin("Unsupported indicator expression", err.msg)
end

function _mock_time_limit_model(limit::Float64; kwargs...)
    factory = optimizer_with_attributes(
        () -> DA.Optimizer(() -> MockSolver(Ipopt.Optimizer; kwargs...),
            HiGHS.Optimizer),
        DA.IterationTimeLimit() => limit)
    model = Model(factory)
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, [1, z[1], z[2], x, x] in DA.DisjunctionSet([
        [MOI.GreaterThan(2.0)], [MOI.GreaterThan(5.0)]]))
    @objective(model, Min, x)
    return model
end

# Strict mocks on both roles run the whole loop (master, NLP, NLPF, cuts)
# against a direct-mode solver contract: rows arrive with function
# constants and the loop must never pass one through.
function test_strict_constant_solvers()
    factory = () -> DA.Optimizer(
        () -> MockSolver(Ipopt.Optimizer, strict_constants = true),
        () -> MockSolver(HiGHS.Optimizer, strict_constants = true))
    model = Model(factory)
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, [1, z[1], z[2], x - 7, x - 5] in DA.DisjunctionSet([
        [MOI.GreaterThan(-5.0)], [MOI.GreaterThan(0.0)]]))
    @objective(model, Min, x)
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test objective_value(model) ≈ 2.0 atol = 1e-5
    @test value(z[1]) ≈ 1.0 atol = 1e-5
end

# The loop deadline passes right after the covering incumbent: the
# mock NLP sleeps past `iteration_time_limit`, so the main loop never
# starts and the incumbent is reported against the time limit. The
# first solve warms up the mock stack so compilation latency cannot
# eat the deadline before the covering pass runs.
function test_time_limit_with_incumbent()
    warmup = _mock_time_limit_model(Inf)
    optimize!(warmup)
    @test objective_value(warmup) ≈ 2.0 atol = 1e-5
    model = _mock_time_limit_model(0.5, sleep_time = 1.5)
    optimize!(model)
    @test termination_status(model) == MOI.TIME_LIMIT
    @test primal_status(model) == MOI.FEASIBLE_POINT
    @test occursin("limit hit", raw_status(model))
end

# The master finishes abnormally after an incumbent exists: the second
# MIP solve of the run, the first master solve after the covering NLP,
# reports a node limit.
function test_master_abnormal_status_with_incumbent()
    solves = Ref(0)
    mip = () -> MockSolver(HiGHS.Optimizer, fail_from = 2,
        shared_solves = solves)
    factory = () -> DA.Optimizer(Ipopt.Optimizer, mip)
    model = Model(factory)
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, [1, z[1], z[2], x, x] in DA.DisjunctionSet([
        [MOI.GreaterThan(2.0)], [MOI.GreaterThan(5.0)]]))
    @objective(model, Min, x)
    optimize!(model)
    @test termination_status(model) == MOI.OTHER_LIMIT
    @test primal_status(model) == MOI.FEASIBLE_POINT
    @test occursin("limit hit", raw_status(model))
end

# The master finishes abnormally before any incumbent: with set
# covering off, the first MIP solve is the master and reports a node
# limit, which surfaces as the master's own status.
function test_master_abnormal_status_no_incumbent()
    mip = () -> MockSolver(HiGHS.Optimizer, fail_from = 1)
    factory = optimizer_with_attributes(
        () -> DA.Optimizer(Ipopt.Optimizer, mip),
        DA.SetCoverIterationLimit() => 0)
    model = Model(factory)
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, [1, z[1], z[2], x, x] in DA.DisjunctionSet([
        [MOI.GreaterThan(2.0)], [MOI.GreaterThan(5.0)]]))
    @objective(model, Min, x)
    optimize!(model)
    @test termination_status(model) == MOI.OTHER_LIMIT
    @test result_count(model) == 0
    @test occursin("master solve finished with status NODE_LIMIT",
        raw_status(model))
end

################################################################################
#                            UNIT TESTS
################################################################################
function test_cut_term_directions()
    x = MOI.VariableIndex(1)
    lin = MOI.ScalarAffineFunction([MOI.ScalarAffineTerm(2.0, x)], 1.0)
    @test length(DA._oa_cut_terms(MOI.LessThan(5.0), lin)) == 1
    @test length(DA._oa_cut_terms(MOI.GreaterThan(5.0), lin)) == 1
    @test length(DA._oa_cut_terms(MOI.EqualTo(5.0), lin)) == 2
    @test length(DA._oa_cut_terms(MOI.Interval(0.0, 5.0), lin)) == 2
    less = only(DA._oa_cut_terms(MOI.LessThan(5.0), lin))
    @test less.constant == -4.0
    greater = only(DA._oa_cut_terms(MOI.GreaterThan(5.0), lin))
    @test greater.constant == 4.0
    @test only(greater.terms).coefficient == -2.0
end

function test_activation_binary()
    z = MOI.VariableIndex(1)
    saf(a, c) = MOI.ScalarAffineFunction([MOI.ScalarAffineTerm(a, z)], c)
    @test DA._activation_binary(saf(1.0, 0.0)) == (z, true)
    @test DA._activation_binary(saf(-1.0, 1.0)) == (z, false)
    @test_throws ErrorException DA._activation_binary(saf(2.0, 0.0))
    @test_throws ErrorException DA._activation_binary(saf(1.0, 3.0))
end

function test_sense_primitives()
    @test DA._penalty_sign(MOI.MIN_SENSE) == 1
    @test DA._penalty_sign(MOI.MAX_SENSE) == -1
    @test DA._worst_objective(MOI.MIN_SENSE) == Inf
    @test DA._worst_objective(MOI.MAX_SENSE) == -Inf
    @test DA._is_better(MOI.MIN_SENSE, 1.0, 2.0)
    @test DA._is_better(MOI.MAX_SENSE, 2.0, 1.0)
    @test DA._gap(MOI.MIN_SENSE, 5.0, 3.0) == 2.0
    @test DA._gap(MOI.MAX_SENSE, 3.0, 5.0) == 2.0
end

function test_linearize_quadratic()
    x = MOI.VariableIndex(1)
    func = MOI.ScalarQuadraticFunction(
        [MOI.ScalarQuadraticTerm(2.0, x, x)],
        MOI.ScalarAffineTerm{Float64}[], 0.0)  # x^2
    linearizer = DA._Linearizer()
    lin = DA._linearize(linearizer, func, Dict(x => 3.0))
    # x^2 at x = 3: 9 + 6 (x - 3) = 6 x - 9
    @test lin.constant ≈ -9.0
    @test only(lin.terms).coefficient ≈ 6.0
    @test length(linearizer.evaluators) == 1
    DA._linearize(linearizer, func, Dict(x => 4.0))
    @test length(linearizer.evaluators) == 1
end

# Nested disjunction: the inner disjunction's activation component is
# the outer indicator, so it selects a mode only while the outer
# disjunct is active and is vacuous otherwise.
function test_nested_disjunction()
    model = Model(_loa_optimizer())
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, zout[1:2], Bin)
    @variable(model, zin[1:2], Bin)
    @constraint(model, [1, zout[1], zout[2], x] in DA.DisjunctionSet([
        [MOI.LessThan(2.0)], MOI.AbstractScalarSet[]]))
    @constraint(model, [1.0zout[2], zin[1], zin[2], x^2, x] in
        DA.DisjunctionSet([[MOI.LessThan(25.0)], [MOI.LessThan(8.0)]]))
    @objective(model, Max, x)
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test objective_value(model) ≈ 8.0 atol = 1e-3
    @test value(zout[2]) ≈ 1.0 atol = 1e-5
    @test value(zin[2]) ≈ 1.0 atol = 1e-5
end

# When the parent disjunct is off, the inner indicators sum to zero
# and the inner rows impose nothing.
function test_nested_disjunction_vacuous()
    model = Model(_loa_optimizer())
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, zout[1:2], Bin)
    @variable(model, zin[1:2], Bin)
    @constraint(model, [1, zout[1], zout[2], x] in DA.DisjunctionSet([
        [MOI.LessThan(2.0)], MOI.AbstractScalarSet[]]))
    @constraint(model, [1.0zout[2], zin[1], zin[2], x, x^2] in
        DA.DisjunctionSet([
            [MOI.GreaterThan(5.0)], [MOI.GreaterThan(36.0)]]))
    @objective(model, Min, x)
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test objective_value(model) ≈ 0.0 atol = 1e-4
    @test value(zout[1]) ≈ 1.0 atol = 1e-5
    @test value(zin[1]) + value(zin[2]) ≈ 0.0 atol = 1e-5
end

# The upfront capability check fails before any subproblem work and
# names the offending inner solver and constraint type.
function test_inner_solver_support_check()
    # HiGHS as the nlp_solver cannot take the quadratic disjunct row
    model = Model(() -> DA.Optimizer(HiGHS.Optimizer))
    set_silent(model)
    @variable(model, 0 <= x <= 4)
    @variable(model, z[1:2], Bin)
    @constraint(model, [1, z[1], z[2], x^2, x] in DA.DisjunctionSet([
        [MOI.LessThan(4.0)], [MOI.LessThan(1.0)]]))
    @objective(model, Min, x)
    err = try
        optimize!(model)
        nothing
    catch e
        e
    end
    @test err isa ErrorException
    @test occursin("nlp_solver", err.msg)
    @test occursin("ScalarQuadraticFunction", err.msg)
    # Ipopt as the mip_solver cannot take the master's discrete parts
    model = Model(() -> DA.Optimizer(Ipopt.Optimizer))
    set_silent(model)
    @variable(model, 0 <= y <= 10)
    @variable(model, w[1:2], Bin)
    @constraint(model, [1, w[1], w[2], y, y] in DA.DisjunctionSet([
        [MOI.GreaterThan(2.0)], [MOI.GreaterThan(5.0)]]))
    @objective(model, Min, y)
    err = try
        optimize!(model)
        nothing
    catch e
        e
    end
    @test err isa ErrorException
    @test occursin("mip_solver", err.msg)
end

# A `SubproblemMethod` object routes the support check, the build, and
# every NLP solve through its own overloads; delegating back to the
# `nothing` path must reproduce the MOI-path answer exactly.
struct _RecordingSubproblems
    log::Vector{Symbol}
end

DA.check_nlp_support(m::_RecordingSubproblems, ::DA.Optimizer,
    ::DA._Problem) = push!(m.log, :check)

function DA.build_subproblem(m::_RecordingSubproblems, model::DA.Optimizer,
    problem::DA._Problem)
    push!(m.log, :build)
    return DA.build_subproblem(nothing, model, problem)
end

function DA.solve_nlp(m::_RecordingSubproblems, model::DA.Optimizer,
    problem::DA._Problem, sub, combination, warm_start;
    time_limit::Float64 = Inf)
    push!(m.log, :solve)
    return DA.solve_nlp(nothing, model, problem, sub, combination,
        warm_start; time_limit)
end

function test_subproblem_method_dispatch()
    method = _RecordingSubproblems(Symbol[])
    model = Model(_loa_optimizer(DA.SubproblemMethod() => method))
    set_silent(model)
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, [1, z[1], z[2], x, x] in DA.DisjunctionSet([
        [MOI.GreaterThan(2.0)], [MOI.GreaterThan(5.0)]]))
    @objective(model, Min, x)
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
    @test objective_value(model) ≈ 2.0 atol = 1e-5
    @test method.log[1] == :check
    @test method.log[2] == :build
    @test count(==(:solve), method.log) >= 1
    @test MOI.get(unsafe_backend(model), DA.SubproblemMethod()) === method
end

# A subproblem method without its own `check_nlp_support` brings its
# own solver, so the nlp_solver check is skipped; HiGHS as the
# nlp_solver would reject the quadratic disjunct row.
struct _UncheckedSubproblems end

function test_subproblem_method_skips_nlp_check()
    model = Model(() -> DA.Optimizer(HiGHS.Optimizer))
    @variable(model, 0 <= x <= 4)
    @variable(model, z[1:2], Bin)
    @constraint(model, [1, z[1], z[2], x^2, x] in DA.DisjunctionSet([
        [MOI.LessThan(4.0)], [MOI.LessThan(1.0)]]))
    @objective(model, Min, x)
    MOI.Utilities.attach_optimizer(model)
    optimizer = unsafe_backend(model)
    problem = DA._build_problem(optimizer)
    @test_throws ErrorException DA._check_inner_support(nothing, optimizer,
        problem)
    @test DA._check_inner_support(_UncheckedSubproblems(), optimizer,
        problem) === nothing
end

# Operator trees demote by degree: powers of a variable or a constant,
# constant products folded, and typed rows nested as arguments.
function test_demote_operator_trees()
    x = MOI.VariableIndex(1)
    tree(head, args...) = MOI.ScalarNonlinearFunction(head, Any[args...])
    affine(a, c) = MOI.ScalarAffineFunction([MOI.ScalarAffineTerm(a, x)], c)
    constant(c) = MOI.ScalarAffineFunction(MOI.ScalarAffineTerm{Float64}[], c)
    square = MOI.Utilities.operate(*, Float64, x, x)
    @test DA._demote(tree(:^, x, 2)) ≈ square
    @test DA._demote(tree(:^, x, 1)) ≈ affine(1.0, 0.0)
    @test DA._demote(tree(:^, x, 0)) ≈ constant(1.0)
    @test DA._demote(tree(:^, 3.0, 2)) ≈ constant(9.0)
    @test DA._demote(tree(:*, 2.0, 3.0, x)) ≈ affine(6.0, 0.0)
    @test DA._degree(square) == 2
    nested = DA._demote(tree(:+, square, affine(2.0, 1.0)))
    @test nested ≈ MOI.Utilities.operate(+, Float64, square, affine(2.0, 1.0))
end

# A master with a solution pool supplies the extra combinations from
# result indices past 1 with no re-solve and no no-good cut; a pool
# entry equal to the proposal is dropped.
function test_pool_candidates()
    mip = () -> MockSolver(HiGHS.Optimizer, pool_size = 2)
    model = Model(() -> DA.Optimizer(Ipopt.Optimizer, mip))
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:2], Bin)
    @constraint(model, [1, z[1], z[2], x, x] in DA.DisjunctionSet([
        [MOI.GreaterThan(2.0)], [MOI.GreaterThan(5.0)]]))
    @objective(model, Min, x)
    MOI.Utilities.attach_optimizer(model)
    optimizer = unsafe_backend(model)
    problem = DA._build_problem(optimizer)
    master = DA._build_master(optimizer, problem)
    MOI.add_constraint(master.model, master.alpha_oa, MOI.GreaterThan(0.0))
    @test DA._solve_master(optimizer, master, Inf)
    @test MOI.get(master.model, MOI.ResultCount()) == 2
    solution = DA._extract_combination(problem, master)
    other = only(c for c in _all_combinations(problem) if c != solution)
    no_goods = MOI.NumberOfConstraints{MOI.ScalarAffineFunction{Float64},
        MOI.GreaterThan{Float64}}()
    rows = MOI.get(master.model, no_goods)
    candidates, excluded = DA._candidate_combinations(nothing, optimizer,
        problem, master, other, nothing, 1, Inf)
    @test !excluded
    @test candidates == [solution]
    dropped, excluded = DA._candidate_combinations(nothing, optimizer,
        problem, master, solution, nothing, 1, Inf)
    @test !excluded
    @test isempty(dropped)
    @test MOI.get(optimizer, DA.MasterSolveCount()) == 1
    @test MOI.get(master.model, no_goods) == rows
end

# More neighbors than asked for: an evenly spaced subset. One
# disjunction of four gives three neighbors; two are asked for.
function test_neighborhood_subset()
    model = Model(_loa_optimizer())
    @variable(model, 0 <= x <= 10)
    @variable(model, z[1:4], Bin)
    @constraint(model, [1, z..., x, x, x, x] in DA.DisjunctionSet(
        [[MOI.LessThan(Float64(k))] for k in 1:4]))
    @objective(model, Min, x)
    MOI.Utilities.attach_optimizer(model)
    optimizer = unsafe_backend(model)
    problem = DA._build_problem(optimizer)
    master = DA._build_master(optimizer, problem)
    disjuncts = only(problem.disjunctions).disjuncts
    proposal = DA._combination(problem, disjuncts[1:1])
    neighbors, excluded = DA._candidate_combinations(DA.Neighborhood(),
        optimizer, problem, master, proposal, nothing, 2, Inf)
    @test !excluded
    @test [only(DA._active_disjuncts(problem, n)) for n in neighbors] ==
        disjuncts[[2, 4]]
end

# The weighted draw follows the weights to either end of the list.
function test_sample_weights()
    rng = DA.Random.MersenneTwister(0)
    @test DA._sample(rng, [:first, :last], [1.0, 0.0]) == :first
    @test DA._sample(rng, [:first, :last], [0.0, 1.0]) == :last
    @test DA._sample(rng, [:only], [1.0]) == :only
    @test DA._sample(rng, [:first, :last], [0.0, 0.0]) in (:first, :last)
end

@testset "LOA loop" begin
    test_linear_disjunction()
    test_row_function_constants()
    test_nested_disjunction()
    test_nested_disjunction_vacuous()
    test_quadratic_row_shapes()
    test_exa_model_subproblems()
    test_exa_model_subproblems_errors()
    test_exa_model_subproblems_any_solver()
    test_exa_model_subproblems_restart()
    test_multi_generation_cuts()
    test_combination_sources()
    test_quadratic_objective()
    test_max_sense_linear()
    test_bound_not_worse_than_incumbent()
    test_two_disjunctions()
    test_nonlinear_global()
    test_nonlinear_exp_global()
    test_nonlinear_equality_global()
    test_nonlinear_equality_disjunct()
    test_nonlinear_interval_disjunct()
    test_complement_indicator()
    test_nlpf_disabled()
    test_nlpf_disabled_infeasible_combination()
    test_nlpf_slacked_rows()
    test_demoted_affine_global()
    test_vector_of_variables_disjunction()
    test_bigm_master_reformulation()
    test_integer_options()
    test_non_indicator_binary()
    test_infeasible_no_incumbent()
    test_time_limit()
    test_iteration_limit_no_incumbent()
    test_iteration_limit_with_incumbent()
    test_master_abnormal_status()
    test_linear_objective_bounds_master()
    test_equality_disjunct_infeasible_combination()
    test_unbounded_model()
    test_nlp_failure_unresolved()
    test_nlp_failure_no_incumbent()
    test_progress_log()
    test_attribute_validation()
    test_nonlinear_indicator_error()
    test_strict_constant_solvers()
    test_time_limit_with_incumbent()
    test_master_abnormal_status_with_incumbent()
    test_master_abnormal_status_no_incumbent()
    test_nonconvex_never_optimal()
    test_feasibility_sense()
    test_linear_interval_disjunct()
    test_reoptimize_resets_results()
    test_bridged_vector_constraint()
    test_inner_solver_support_check()
    test_subproblem_method_dispatch()
end

@testset "LOA units" begin
    test_set_cover_model()
    test_penalized_slack_objective()
    test_set_cover_problem_master()
    test_cut_term_directions()
    test_activation_binary()
    test_sense_primitives()
    test_linearize_quadratic()
    test_subproblem_method_skips_nlp_check()
    test_demote_operator_trees()
    test_pool_candidates()
    test_neighborhood_subset()
    test_sample_weights()
end
