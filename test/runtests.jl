using Drill
using Test
using ParallelTestRunner

testsuite = filter(
    p -> !startswith(first(p), "reactant/") && first(p) != "setup",
    find_tests(@__DIR__),
)
ParallelTestRunner.runtests(Drill, ARGS; testsuite)
