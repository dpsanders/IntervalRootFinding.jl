using IntervalRootFinding, IntervalArithmetic, Test

@testset "BigFloat precision" begin
    # User can pass `abstol::BigFloat` alone; reltol and where_bisect
    # are promoted automatically.
    @testset "abstol alone promotes reltol/where_bisect" begin
        f(x) = [x[1]^2 + x[2]^2 - 1, x[1] - x[2]]
        X = [interval(big"-5", big"5"), interval(big"-5", big"5")]
        rts = roots(f, X; contractor = Krawczyk, abstol = big"1e-20")
        @test length(rts) == 2
        @test all(r -> root_status(r) == :unique, rts)
        for r in rts
            b = root_region(r)
            @test diam(b[1]) < big"1e-18"
            @test diam(b[2]) < big"1e-18"
        end
    end

    # Scalar 1-D with BigFloat
    @testset "1-D BigFloat" begin
        rts = roots(x -> x^2 - 2, interval(big"0", big"10");
                    contractor = Krawczyk, abstol = big"1e-30")
        @test length(rts) == 1
        b = root_region(rts[1])
        @test diam(b) < big"1e-25"
        @test in_interval(sqrt(big(2)), b)
    end

    # refine_precision: :unique rts pass through unchanged,
    # :unknown gets retried (we just check it runs and returns a
    # Vector{Root} — deeper behaviour depends on the problem class).
    @testset "refine_precision passes through :unique" begin
        f(x) = [x[1]^2 + x[2]^2 - 1, x[1] - x[2]]
        X = [interval(-5.0, 5.0), interval(-5.0, 5.0)]
        rts = roots(f, X; contractor = Krawczyk)
        @test all(r -> root_status(r) == :unique, rts)
        refined = refine_precision(rts, f; precision = 64)
        @test length(refined) == length(rts)
        @test all(r -> root_status(r) == :unique, refined)
    end
end
