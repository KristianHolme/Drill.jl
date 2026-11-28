using Drill
using Test
using ParallelTestRunner

testsuite = find_tests(@__DIR__)
ParallelTestRunner.runtests(Drill, ARGS; testsuite)
