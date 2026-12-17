using AutoRIFT: ImagePair, preprocess, replace_nonfinite, highpass, wallis, valid, WallisHighpass, Destripe, destripe,
                workspace, correlate!, peak_offset, bytescale

@testset "ImagePair construction" begin
    a = rand(Float32, 8, 8)
    b = rand(Float32, 8, 8)
    p = ImagePair(a, b)
    @test size(p) == (8, 8)
    @test eltype(p) === Float32
    @test all(p.reference_valid)

    # Non-finite input is invalid by default...
    a2 = copy(a)
    a2[3, 3] = NaN32
    p = ImagePair(a2, b)
    @test !p.reference_valid[3, 3]
    @test p.secondary_valid[3, 3]
    @test !valid(p)[3, 3]          # the intersection

    # ...but zero is NOT, since it is a legitimate radiance value. The reference
    # conflates zero with no-data, which misclassifies genuinely dark pixels.
    a3 = copy(a)
    a3[4, 4] = 0.0f0
    @test ImagePair(a3, b).reference_valid[4, 4]

    # An explicit mask is honoured, for sensors that do use a fill value.
    m = trues(8, 8)
    m[5, 5] = false
    @test !ImagePair(a, b; reference_valid = m).reference_valid[5, 5]

    @test_throws DimensionMismatch ImagePair(rand(Float32, 8, 8), rand(Float32, 8, 9))
    @test_throws DimensionMismatch ImagePair(a, b; reference_valid = trues(4, 4))
end

@testset "the mask intersection is independent of how it is split" begin
    # `valid` returns a `BitMatrix`, which packs 64 pixels into each word, and it fills those words
    # from several tasks on a scene this size. 513 x 513 is both above that threshold and not a
    # multiple of 64, so the last word is partly outside the image.
    nr, nc = 513, 513
    a = Float32[(i * 5 + j) % 13 == 0 ? NaN32 : Float32(i) for i in 1:nr, j in 1:nc]
    b = Float32[(i + j * 3) % 7 == 0 ? Inf32 : Float32(j) for i in 1:nr, j in 1:nc]
    want = [isfinite(a[i, j]) & isfinite(b[i, j]) for i in 1:nr, j in 1:nc]

    v = valid(ImagePair(a, b))
    @test v == want
    # A word beyond the last pixel has to stay clear, or a later `count` reads pixels that are not
    # there.
    @test count(v) == count(want)

    # Masks given as arrays take the same route, packed or not.
    @test valid(ImagePair(a, b; reference_valid = BitMatrix(want),
                          secondary_valid = trues(nr, nc))) == want
    @test valid(ImagePair(a, b; reference_valid = want,
                          secondary_valid = trues(nr, nc))) == want
end

@testset "highpass removes a gradient" begin
    # What the filter is for: an illumination ramp is exactly the low-frequency content
    # that differs between two acquisitions and must not drive the correlation.
    n = 40
    ramp = Float32[0.01f0 * (i + 2j) for i in 1:n, j in 1:n]
    out = highpass(ramp, trues(n, n), 5)
    # In the interior the ramp is removed almost entirely; a linear function has no
    # high-frequency content, so the residual is rounding.
    interior = out[6:(n - 5), 6:(n - 5)]
    @test maximum(abs, interior) < 1e-4

    # Texture survives.
    tex = synthetic_texture(n; seed = 3)
    out = highpass(tex, trues(n, n), 5)
    @test Statistics.std(out[6:(n - 5), 6:(n - 5)]) > 0.01
    # And the local mean is what was removed, so the result is centred near zero.
    @test abs(Statistics.mean(out[6:(n - 5), 6:(n - 5)])) < 0.02
end

@testset "invalid pixels do not bias the local mean" begin
    # The difference from the reference, which zero-pads its convolution and so lets a
    # no-data border pull the local mean of every pixel near it toward zero.
    n = 20
    img = fill(10.0f0, n, n)
    mask = trues(n, n)
    mask[1:5, :] .= false          # a no-data band along the top
    img[1:5, :] .= 0.0f0           # fill values, as a sensor would write them

    out = highpass(img, mask, 5)
    # Just below the border the image is uniform, so a mask-aware high-pass returns
    # zero there. Including the fill values would return a large positive residual.
    @test abs(out[8, 10]) < 1e-4
    @test abs(out[7, 10]) < 1e-4
    # Inside the invalid band there is no measurement at all.
    @test isnan(out[3, 10])
end

@testset "wallis equalises contrast" begin
    # Two halves of a scene with the same texture but different contrast and brightness,
    # as a shadowed and a sunlit slope would be. Wallis should make them comparable.
    n = 60
    tex = synthetic_texture(n; seed = 5)
    img = copy(tex)
    img[:, 1:(n ÷ 2)] .= 0.2f0 .+ 0.1f0 .* tex[:, 1:(n ÷ 2)]        # dim, low contrast
    img[:, (n ÷ 2 + 1):end] .= 0.7f0 .+ 0.5f0 .* tex[:, (n ÷ 2 + 1):end]  # bright, high

    out = wallis(img, trues(n, n), 5)
    lo = out[10:(n - 10), 8:(n ÷ 2 - 8)]
    hi = out[10:(n - 10), (n ÷ 2 + 8):(n - 8)]
    # After normalisation the two halves have comparable spread, where before they
    # differed fivefold.
    @test 0.5 < Statistics.std(lo) / Statistics.std(hi) < 2.0
    @test Statistics.std(img[:, 1:(n ÷ 2)]) / Statistics.std(img[:, (n ÷ 2 + 1):end]) < 0.3
end

@testset "wallis_highpass is Wallis then a high-pass where contrast is uniform" begin
    # Uniform-contrast texture: the local standard deviation is close to constant across the 9-pixel reach of
    # the two box means, so the single pass and the two passes agree closely; they differ where contrast
    # changes, which is the approximation the filter makes.
    n = 200
    img = 100 .+ 20 .* synthetic_texture(n; seed = 7)
    mask = trues(n, n)
    single = AutoRIFT.wallis_highpass(img, mask, 5)
    w, wv = preprocess(img, mask, Wallis(5, 0.0))
    two, tv = preprocess(w, wv, Highpass(5))
    inner = 10:(n - 10)
    a = vec(single[inner, inner]); b = vec(two[inner, inner])
    @test Statistics.cor(a, b) > 0.97
    # And it is a stronger high-pass than Wallis alone: a slow ramp added to the scene changes the output
    # less.
    ramp = Float32.(0.5 .* (1:n)) * ones(Float32, n)'
    d1 = AutoRIFT.wallis_highpass(img .+ ramp, mask, 5) .- single
    d0 = AutoRIFT.wallis(img .+ ramp, mask, 5) .- AutoRIFT.wallis(img, mask, 5)
    @test Statistics.std(d1[inner, inner]) < Statistics.std(d0[inner, inner])
    # A uniform window has no contrast, so the output is undefined there, as for Wallis.
    @test all(isnan, AutoRIFT.wallis_highpass(fill(5.0f0, 20, 20), trues(20, 20), 5))
    @test AutoRIFT.params(; preprocess = :wallis_highpass).preprocess == WallisHighpass(5, 0.0)
end

@testset "wallis handles a zero-variance window" begin
    # A uniform region has no texture to normalise, so the result is undefined rather
    # than infinite. In the reference this path produced NaN from a negative variance --
    # a precision artefact rather than a real absence of data.
    n = 20
    img = fill(5.0f0, n, n)
    out = wallis(img, trues(n, n), 5)
    @test all(isnan, out)
    @test !any(isinf, out)

    # min_std floors the divisor, which limits noise amplification in near-textureless
    # areas rather than rejecting them.
    img = fill(5.0f0, n, n)
    img[10, 10] = 5.01f0
    out = wallis(img, trues(n, n), 5, 0.1)
    @test isfinite(out[10, 10])
    @test abs(out[10, 10]) < 1.0        # bounded by the floor, not amplified
end

@testset "preprocess shrinks the validity mask" begin
    # A filter with a w-wide window spreads each invalid pixel over a w-wide
    # neighbourhood: an output computed partly from fill values is not a measurement.
    n = 30
    a = synthetic_texture(n; seed = 1)
    b = synthetic_texture(n; seed = 2)
    ma = trues(n, n)
    ma[15, 15] = false
    p = ImagePair(a, b; reference_valid = ma)

    q = preprocess(p, Highpass(; width = 5))
    # The single invalid pixel invalidates its whole 5x5 neighbourhood.
    @test !q.reference_valid[15, 15]
    @test !q.reference_valid[13, 13]
    @test !q.reference_valid[17, 17]
    @test q.reference_valid[12, 12]      # just outside the footprint
    # The other image is untouched.
    @test all(q.secondary_valid)
    # Output is finite everywhere, with the mask carrying the information about what is
    # real -- so downstream arithmetic never has to guard against NaN.
    @test all(isfinite, q.reference)
    @test count(q.reference_valid) < count(ma)
end

@testset "preprocess accepts Symbols and methods" begin
    n = 20
    p = ImagePair(synthetic_texture(n; seed = 1), synthetic_texture(n; seed = 2))
    @test preprocess(p, :highpass).reference isa Matrix{Float32}
    @test preprocess(p, :none).reference == Float32.(p.reference)
    @test preprocess(p, Highpass(; width = 7)) isa ImagePair
    @test preprocess(p, Wallis(; width = 5)) isa ImagePair
    @test_throws "not recognised" preprocess(p, :sharpen)
end

@testset "non-finite pixels become zero, and the type is preserved" begin
    # The images reach the correlator in the caller's own type: nothing here converts, so an
    # integer image stays 2 bytes per pixel rather than becoming 4.
    for T in (Float32, Float64, Int16, UInt8)
        img = synthetic_texture(20; seed = 7, T)
        out, _ = replace_nonfinite(img, trues(20, 20))
        @test eltype(out) === T
        @test out == img
        # A copy, not an alias: the pipeline must not write through to the caller's array.
        @test out !== img
    end

    # NaN and Inf become zero so downstream arithmetic stays finite. The mask is what records
    # that those pixels carry no information, which is why the value itself can be anything.
    img = Float32[1 NaN32; Inf32 -Inf32]
    out, mask = replace_nonfinite(img, trues(2, 2))
    @test out == Float32[1 0; 0 0]
    @test all(mask)

    # Complex is non-finite if either component is, and the same replacement applies.
    z = ComplexF32[1+2im NaN32+0im; 0+NaN32*im 3-1im]
    zout, _ = replace_nonfinite(z, trues(2, 2))
    @test zout == ComplexF32[1+2im 0; 0 3-1im]

    # An integer image cannot hold a non-finite value, so nothing is replaced.
    iout, _ = replace_nonfinite(Int16[1 -2; 3 -4], trues(2, 2))
    @test iout == Int16[1 -2; 3 -4]
end

@testset "filtering improves correlation across a brightness change" begin
    # The end-to-end justification for this whole file. Two views of the same scene, one
    # with a strong multiplicative and additive brightness change, correlated at a known
    # zero shift. Unfiltered ZNCC already handles a global affine change by construction,
    # so the test uses a *spatially varying* change, which it does not.
    n = 200
    tex = synthetic_texture(n; seed = 11)
    ramp = Float32[0.4f0 + 0.006f0 * j for _ in 1:n, j in 1:n]
    a = tex
    b = tex .* ramp .+ (ramp .- 0.4f0)          # gain and offset both vary across x

    cs, r = 32, 10
    cx = cy = 100
    ws = workspace(Float32, cs, r)

    function corr_at(ref, sec)
        chip, search = chip_and_window(sec, (cy, cx), cs, r; window_from = ref)
        surface = correlate!(ws, search, chip, r)
        return peak_offset(surface, (r, r))
    end

    dx_raw, dy_raw, c_raw = corr_at(a, b)
    fp = preprocess(ImagePair(a, b), Highpass(; width = 5))
    dx_f, dy_f, c_f = corr_at(fp.reference, fp.secondary)

    # Both should find zero displacement -- the scene did not move.
    @test (dx_f, dy_f) == (0.0, 0.0)
    # Filtering raises the peak correlation, which is the quality measure the outlier
    # filter and any downstream weighting depend on.
    @test c_f > c_raw
    @test c_f > 0.95
end

# ---------------------------------------------------------------------------
# The decibel filters and the derivative kernels built on them
# ---------------------------------------------------------------------------

@testset "derivative kernels match OpenCV's getDerivKernels" begin
    # Pinned against `cv2.getDerivKernels(order, 0, w, normalize=false)`, which is what the
    # reference builds `Sobel` and `Laplacian` from. Deriving these independently is a second
    # chance to get the scale wrong -- for widths above 3 they are binomial-difference kernels
    # whose magnitude grows with width, and Julia's `Kernel.sobel` uses a different, normalized,
    # 3x3-only convention.
    expected = Dict(
        (3, 1) => ([-1, 0, 1], [1, 2, 1]),
        (3, 2) => ([1, -2, 1], [1, 2, 1]),
        (5, 1) => ([-1, -2, 0, 2, 1], [1, 4, 6, 4, 1]),
        (5, 2) => ([1, 0, -2, 0, 1], [1, 4, 6, 4, 1]),
        (7, 1) => ([-1, -4, -5, 0, 5, 4, 1], [1, 6, 15, 20, 15, 6, 1]),
        (7, 2) => ([1, 2, -1, -4, -1, 2, 1], [1, 6, 15, 20, 15, 6, 1]),
    )
    for ((w, order), (deriv, smooth)) in expected
        d, s = AutoRIFT._deriv_kernels(w, order)
        @test Int.(d) == deriv
        @test Int.(s) == smooth
    end

    # A derivative kernel sums to zero, which is what makes it blind to a constant offset. This
    # is the property `Laplacian` relies on to remove multiplicative brightness in decibels.
    for w in (3, 5, 7), order in (1, 2)
        d, s = AutoRIFT._deriv_kernels(w, order)
        @test sum(d) == 0
        @test sum(s) > 0
    end

    @test_throws "must be odd and at least 3" AutoRIFT._deriv_kernels(4, 1)
    @test_throws "order must be 1 or 2" AutoRIFT._deriv_kernels(5, 3)
end

@testset "decibel converts amplitude and drops what has no logarithm" begin
    img = Float32[1 10 100; 1000 0 -5; 0.1 0.01 2]
    mask = trues(3, 3)
    out, v = AutoRIFT.decibel(img, mask)

    @test out[1, 1] ≈ 0.0f0                      # 20*log10(1) == 0
    @test out[1, 2] ≈ 20.0f0                     # 20*log10(10)
    @test out[1, 3] ≈ 40.0f0
    @test out[2, 1] ≈ 60.0f0
    # `20 log10` and not `10 log10`: the input is amplitude, so a factor of ten is 20 dB.
    @test out[1, 2] - out[1, 1] ≈ 20.0f0

    # Zero and negative amplitudes have no decibel value. They leave the mask rather than
    # becoming -Inf or NaN, which is where this departs from the reference.
    @test !v[2, 2]
    @test !v[2, 3]
    @test isfinite(out[2, 2])
    @test all(isfinite, out)
    @test count(v) == 7

    # An already-invalid pixel stays invalid whatever its value.
    m2 = trues(3, 3)
    m2[1, 1] = false
    _, v2 = AutoRIFT.decibel(img, m2)
    @test !v2[1, 1]
end

@testset "sobel is the summed kernel, not a gradient magnitude" begin
    # The reference adds the x and y derivative kernels and convolves once, so the filter is
    # directional: `Gx + Gy`. A gradient magnitude would be non-negative everywhere and
    # symmetric under transposition; this is neither, and a future edit that "fixes" it into a
    # magnitude would change every result.
    img = synthetic_texture(48; seed = 4) .+ 1.0f0
    mask = trues(48, 48)
    out = AutoRIFT.sobel(img, mask, 5)

    @test any(<(0), out)                          # signed, so not a magnitude
    inner = 5:44
    @test !all(isapprox.(out[inner, inner], permutedims(AutoRIFT.sobel(permutedims(img),
                                                                      mask, 5))[inner, inner]))

    # Blind to a constant offset, because the kernel sums to zero.
    shifted = AutoRIFT.sobel(img .+ 100.0f0, mask, 5)
    @test out[inner, inner] ≈ shifted[inner, inner] rtol=1e-4
end

@testset "laplacian works in decibels, so it is blind to a brightness scale" begin
    # The log comes first, and that ordering is the whole point: radar brightness varies
    # multiplicatively, so scaling the scene is an additive offset in decibels, which a
    # zero-sum second-derivative kernel removes. On raw amplitude the same scaling would
    # multiply the output.
    img = synthetic_texture(48; seed = 6) .+ 1.0f0
    mask = trues(48, 48)
    inner = 5:44

    plain = AutoRIFT.laplacian(img, mask, 5)
    scaled = AutoRIFT.laplacian(img .* 8.0f0, mask, 5)
    @test plain[inner, inner] ≈ scaled[inner, inner] rtol=1e-3

    # Not the same as a Laplacian of the raw amplitude, which is what makes the ordering
    # observable rather than a stylistic note.
    raw = AutoRIFT._convolve_masked(img, mask, AutoRIFT._summed_deriv_kernel(5, 2))
    @test !isapprox(plain[inner, inner], raw[inner, inner]; rtol = 1e-2)
end

@testset "wallis_gapfill fills interior gaps and excludes the border" begin
    n = 120
    # Landsat-like digital numbers: `std_cutoff` is an absolute threshold on the local standard
    # deviation, so it only means "low contrast" against imagery of a realistic scale.
    img = synthetic_texture(n; seed = 8) .* 2000.0f0 .+ 500.0f0
    mask = trues(n, n)
    # An interior gap, as a post-2003 Landsat-7 scan-line gap would appear.
    mask[40:60, 30:36] .= false
    # And an outer no-data margin deep enough that its far side is beyond `GAPFILL_REACH` from
    # any real pixel. Depth is what distinguishes the two cases: a thin margin is within reach of
    # data and so is filled like any interior gap, which is correct -- only a pixel with no nearby
    # data to be statistically consistent with is excluded.
    margin = 2 * ceil(Int, AutoRIFT.GAPFILL_REACH)
    mask[1:margin, :] .= false

    out, v = AutoRIFT.wallis_gapfill(img, mask, 5, 0.25; rng = Random.Xoshiro(1))

    @test size(out) == (n, n)
    @test all(isfinite, out)
    # The interior gap becomes valid -- that is what stops it masking out its neighbourhood.
    @test all(v[45:55, 31:35])
    # The top of a deep margin is beyond reach of any data, so it stays invalid.
    @test !v[1, 60]
    # Its inner edge is within reach, so it is filled rather than excluded.
    @test v[margin, 60]
    # Real data away from either stays measured, and normalized rather than replaced.
    @test v[80, 80]

    # Reproducible from the seed, which the reference is not: it draws from NumPy's unseeded
    # global generator, so two runs of the same scene disagree.
    again, _ = AutoRIFT.wallis_gapfill(img, mask, 5, 0.25; rng = Random.Xoshiro(1))
    @test isequal(out, again)
    other, _ = AutoRIFT.wallis_gapfill(img, mask, 5, 0.25; rng = Random.Xoshiro(2))
    @test !isequal(out, other)
end

@testset "the local standard deviation carries the Bessel correction" begin
    # The reference scales by `sqrt(n / (n - 1))` with `n` the kernel *area*, not the per-window
    # valid count -- which is what makes it a single multiply. Matching it exactly is what keeps
    # `WallisGapfill`'s `std_cutoff`, an absolute threshold on this quantity, mean the same thing
    # here as there.
    for w in (3, 5, 21)
        n = w * w
        @test AutoRIFT._bessel_factor(w) ≈ Float32(sqrt(n / (n - 1)))
    end
    # A single-pixel window has no spread to correct and must not divide by zero.
    @test AutoRIFT._bessel_factor(1) == 1.0f0

    # The correction is a constant factor on the whole field, so `wallis` scales by exactly its
    # reciprocal. Asserted against a hand-computed window rather than against itself.
    img = Float32[0 0 0 0 0; 0 1 2 3 0; 0 4 5 6 0; 0 7 8 9 0; 0 0 0 0 0]
    mask = trues(5, 5)
    out = AutoRIFT.wallis(img, mask, 3, 0.0)
    centre = img[2:4, 2:4]
    mu = sum(centre) / 9
    sigma = sqrt(sum((centre .- mu) .^ 2) / 9) * sqrt(9 / 8)
    @test out[3, 3] ≈ (img[3, 3] - mu) / sigma rtol=1e-5
end

@testset "every PreprocessMethod runs on the input it documents" begin
    # The gap this closes: `Sobel`, `Laplacian`, `Decibel` and `WallisGapfill` were exported,
    # documented, resolvable from a keyword symbol, and had `filter_width`/`filter_reach`
    # methods -- but no `preprocess` method, so each threw a `MethodError` from inside the run.
    img = synthetic_texture(40; seed = 9) .* 1000.0f0 .+ 500.0f0
    mask = trues(40, 40)
    for m in (NoPreprocess(), Highpass(; width = 5), Wallis(), WallisHighpass(), WallisGapfill(),
              Sobel(), Laplacian(), Decibel())
        out, v = preprocess(img, mask, m)
        @test size(out) == size(img)
        @test size(v) == size(mask)
        @test all(isfinite, out)
        @test any(v)
    end

    # Complex input is still refused for every amplitude filter, naming the two things a caller
    # probably wants instead.
    cimg = rand(ComplexF32, 16, 16)
    cmask = trues(16, 16)
    for m in (Highpass(), Wallis(), WallisHighpass(), WallisGapfill(), Sobel(), Laplacian(), Decibel())
        @test_throws "amplitude filter and the image is complex" preprocess(cimg, cmask, m)
    end

    # And the seed-carrying form forwards to the three-argument one for every filter that
    # ignores it, so `_prepare` need not know which filter it holds.
    for m in (NoPreprocess(), Highpass(; width = 5), Wallis(), Sobel(), Laplacian(), Decibel())
        a, _ = preprocess(img, mask, m)
        b, _ = preprocess(img, mask, m, UInt64(12345))
        @test isequal(a, b)
    end
end

@testset "the default mask is lazy, and materializes only where it must" begin
    # `process_block_size` promises that no array the size of the scene is formed. A default mask
    # built with `map(isfinite, img)` broke that promise before any block was touched: it read every
    # pixel of an input that may be on disk and allocated a scene-sized `Matrix{Bool}` per image.
    #
    # Counting reads asserts the property structurally rather than by watching RSS, which measures
    # allocator slack as much as requirement.
    mutable struct CountingRead{T} <: AbstractMatrix{T}
        data::Matrix{T}
        reads::Int
    end
    Base.size(c::CountingRead) = size(c.data)
    Base.getindex(c::CountingRead, i::Int...) = (c.reads += 1; c.data[i...])

    n = 64
    a = CountingRead(rand(Float32, n, n) .+ 1.0f0, 0)
    b = CountingRead(rand(Float32, n, n) .+ 1.0f0, 0)
    pair = ImagePair(a, b)

    # Construction touches neither image.
    @test a.reads == 0
    @test b.reads == 0
    @test pair.reference_valid isa AutoRIFT.FiniteMask
    # And allocates nothing of the scene's size: two wrappers, not two masks.
    @test (@allocated ImagePair(a, b)) < 1024

    # It still answers correctly, element by element.
    withnan = copy(a.data)
    withnan[7, 9] = NaN32
    lazy = AutoRIFT.FiniteMask(withnan)
    @test size(lazy) == (n, n)
    @test !lazy[7, 9]
    @test lazy[1, 1]
    @test collect(lazy) == map(isfinite, withnan)

    # A window read costs the window, which is what makes a blocked run bound memory: the seam is
    # `_read_block!`'s `copyto!` over a view, and it needs no method of its own for this.
    c = CountingRead(rand(Float32, n, n), 0)
    dest = Matrix{Bool}(undef, 10, 10)
    AutoRIFT._read_block!(dest, AutoRIFT.FiniteMask(c), 21:30, 31:40)
    @test c.reads == 100
    @test dest == map(isfinite, c.data[21:30, 31:40])

    # `resident` is identity for a stored mask and one pass for a computed one, so the whole-array
    # reductions the filters begin with never see a lazy mask.
    dense = trues(4, 4)
    @test AutoRIFT.resident(dense) === dense
    made = AutoRIFT.resident(AutoRIFT.FiniteMask(rand(Float32, 4, 4)))
    @test made isa Matrix{Bool}
    @test all(made)
end

@testset "a pair may mix image and mask containers" begin
    # A single shared type parameter for the two images, and another for the two masks, made these
    # a `MethodError`. Both arise in ordinary use: a time series advances one image at a time, and a
    # caller masking one image explicitly leaves the other to the default.
    img = rand(Float32, 8, 8) .+ 1.0f0

    # A resident reference against a view of the same data.
    @test ImagePair(img, view(img, :, :)) isa ImagePair

    # A supplied dense mask beside a defaulted lazy one.
    mixed = ImagePair(img, img; reference_valid = trues(8, 8))
    @test mixed.reference_valid isa AbstractMatrix{Bool}
    @test mixed.secondary_valid isa AutoRIFT.FiniteMask

    # A supplied mask is passed through rather than converted, which is what keeps a lazy `Raster`
    # mask lazy and what lets `Cache` recognise an unchanged image by identity.
    bits = trues(8, 8)
    @test ImagePair(img, img; reference_valid = bits).reference_valid === bits

    # Sizes are still checked across every combination.
    @test_throws DimensionMismatch ImagePair(img, img; secondary_valid = trues(4, 4))
end

@testset "slabbed filtering reproduces the whole-image result" begin
    # `AutoRIFT._slabbable` is `false` for every method, so `_slabbed` never selects this path and
    # nothing else reaches it. It is tested directly because the property it would need is the hard
    # part: a slab grown by `filter_reach` must give each of its own rows the value a whole-image
    # call gives it, *bit for bit*, which requires the slab's band seams to land where the
    # whole-image scan's do. Enabling the trait without this holding would silently change output.
    #
    # `_slabbable` is bypassed rather than set, so the check does not depend on the trait's value.
    Threads.nthreads() > 1 || return

    rng = Random.MersenneTwister(0x5ab)
    for (nrows, ncols) in ((257, 96), (512, 64))
        img = rand(rng, Float32, nrows, ncols) .* 100.0f0 .+ 10.0f0
        mask = trues(nrows, ncols)
        mask[rand(rng, CartesianIndices(mask), nrows)] .= false

        for method in (:highpass, :wallis, :sobel, :laplacian, :decibel)
            p = AutoRIFT.params(; preprocess = method, filter_width = 5, threaded = true)
            AutoRIFT.filter_reach(p.preprocess) < 0 && continue

            slabbed, sv = AutoRIFT._preprocess_slabbed(img, mask, p)
            serial, cv = AutoRIFT.preprocess(img, mask, p.preprocess, p.rng_seed)

            @test slabbed == serial
            @test sv == cv
        end
    end
end

@testset "_masked_boxmean! and _masked_boxstd preserve Float64 precision" begin
    # dev/CORRECTNESS.md item 1c: the dense path (`all(mask)`) sums `img` in its own type; the masked
    # path used to narrow through a fixed `Float32` scratch regardless, so a `Float64` image reached a
    # different answer depending only on whether a gap existed *anywhere* in the array handed to one
    # call and not the other — not on anything near the pixel in question.
    rng = Random.MersenneTwister(0x1c7)
    n = 64
    w = 5
    img64 = rand(rng, Float64, n, n) .* 200 .+ 50

    # The whole array takes the masked path (one far corner pixel is invalid); an interior block with
    # no gap of its own takes the dense path. Comparable interior pixels must agree exactly.
    mask = trues(n, n)
    mask[end, end] = false
    whole = AutoRIFT._masked_boxmean(img64, mask, w)

    rows = 5:40
    cols = 5:40
    block = img64[rows, cols]
    bmask = trues(size(block))
    isolated = AutoRIFT._masked_boxmean(block, bmask, w)

    inner = 3:33   # clear of the block's own filter edge: margin 2-3 against the width-5 radius of 2
    @test whole[rows[inner], cols[inner]] == isolated[inner, inner]

    # The variance has to narrow at the same point as the mean, or the two disagree with each other
    # within one `wallis` call instead of across calls.
    meanw = AutoRIFT._masked_boxmean(img64, mask, w)
    stdw = AutoRIFT._masked_boxstd(img64, mask, meanw, w)
    meani = AutoRIFT._masked_boxmean(block, bmask, w)
    stdi = AutoRIFT._masked_boxstd(block, bmask, meani, w)
    @test stdw[rows[inner], cols[inner]] == stdi[inner, inner]

    # Narrower types are untouched: the scratch stays Float32, as it already was.
    img32 = Float32.(img64)
    block32 = Float32.(block)
    whole32 = AutoRIFT._masked_boxmean(img32, mask, w)
    isolated32 = AutoRIFT._masked_boxmean(block32, bmask, w)
    @test whole32[rows[inner], cols[inner]] == isolated32[inner, inner]

    # A caller-supplied scratch of the wrong element type is refused rather than silently narrowing.
    bad_scratch = Matrix{Float32}(undef, size(img64))
    @test_throws "scratch must be Matrix{Float64}" AutoRIFT._masked_boxmean!(
        Matrix{Float32}(undef, size(img64)), img64, mask, w, bad_scratch)
end

@testset "block_buffers' filter scratch follows the pair's element type" begin
    p = AutoRIFT.params(; chip_size = 8, search_radius = 4)
    layout = AutoRIFT.block_layout(AutoRIFT.gridpoints((64, 64), 8; chip_size = 8, search_radius = 4),
                                   p, (64, 64), (64, 64))
    buf64 = AutoRIFT.block_buffers(ImagePair(rand(Float64, 64, 64), rand(Float64, 64, 64)), layout)
    @test eltype(buf64.filter_scratch) == Float64

    buf32 = AutoRIFT.block_buffers(ImagePair(rand(Float32, 64, 64), rand(Float32, 64, 64)), layout)
    @test eltype(buf32.filter_scratch) == Float32

    bufu8 = AutoRIFT.block_buffers(
        ImagePair(rand(UInt8, 64, 64), rand(UInt8, 64, 64)), layout)
    @test eltype(bufu8.filter_scratch) == Float32
end

# ---------------------------------------------------------------------------
# The Landsat 7 scan-line gap filter, against the reference's own output
# ---------------------------------------------------------------------------
#
# `_wallis_filter_fill` (`autoRIFT.py:69-126`) is the filter Landsat 7 and any L8 paired with an L7 take
# (`process.py:321-325`), and the only preprocessing method that draws random numbers. That is why its
# *masks* are pinned exactly and its *values* are not: the reference fills gaps from an unseeded
# `np.random.default_rng`, so two of its own runs disagree there and no comparison of filled values means
# anything.
#
# What the fixtures pin is every deterministic decision the filter makes — which pixels are gaps, which are
# within reach of data, which are low-contrast, and which end up filled. Those are the decisions that
# propagate: a filled pixel is marked *valid*, so it stops masking out its neighbours, and getting the set
# wrong changes coverage across the whole scene.
if !has_fixtures()
    @info "Fixture corpus absent; skipping the wallis-fill comparison."
else
    @testset "wallis gap fill: every mask is exact" begin
        for name in ("stripes", "margin", "flatpatch"),
            (w, cs) in ((5, "0p25"), (5, "1p0"), (3, "0p25"))

            f = fixture("wallisfill/$(name)_w$(w)_c$(cs)")
            a = f.arrays
            # `mask` is *valid*, where the reference's `invalid_data` is its complement. The polarity is
            # asserted rather than assumed: passing the wrong one still runs and reports a plausible
            # 4,512-pixel disagreement, which reads as a defect rather than as a harness error.
            valid = a.invalid .== 0
            @test count(valid) + count(a.invalid .!= 0) == length(valid)

            buff = AutoRIFT._gapfill_buffer(w)
            # `potential_data`: within `GAPFILL_REACH` of real data. The reference writes it as
            # `distanceTransform(invalid) < 30`, which measures each invalid pixel's distance to the
            # nearest *valid* one — so the Julia form dilates the valid set, not the invalid one.
            near = AutoRIFT.dilate_within(valid, AutoRIFT.GAPFILL_REACH)
            @test near == (a.potential .!= 0)

            # `missing_data`: those interior gaps grown by `buff`.
            gaps = AutoRIFT.dilate_within(near .& .!valid, buff)
            @test gaps == (a.missing .!= 0)

            # `zero_mask`: the complement of the valid domain, and the mask the *pipeline* consumes —
            # `process.py` writes it to disk beside the filtered scene.
            @test .!(valid .| gaps) == (a.zero_mask .!= 0)
        end
    end

    @testset "wallis gap fill: the statistics differ, deliberately and in two ways" begin
        # Every mask above is exact while the standard deviation still differs. Two causes remain, each a
        # choice the reference made:
        #
        #   1. **The gap zeros are in its statistics.** It detects gaps as `isclose(image, 0)` and then
        #      computes the local mean and standard deviation over the raw array anyway, so a window
        #      touching a gap is normalized by a spread the gap itself created. AutoRIFT.jl excludes them
        #      via the mask, which is the difference `wallis_gapfill`'s docstring records. On this striped
        #      fixture it is the dominant term by far, which is why the fixture cannot isolate either of
        #      the others.
        #   2. **Mixed border modes inside one filter.** `_remove_local_mean` uses `BORDER_CONSTANT`
        #      while `_preprocess_filt_std` uses `BORDER_REFLECT`, so the numerator and the divisor
        #      disagree about the border within a single call.
        #
        # The variance *formula* used to be a third cause and is no longer: `_masked_boxstd` computes the
        # reference's `E[x²] − E[x]²` clipped at zero, adopted for agreement and carried as
        # `dev/CORRECTNESS.md` item 4.
        #
        # This testset asserts the *shape* of the disagreement rather than tolerating it: the masks are
        # exact, the values are not, and the difference is confined to the border and the gap
        # neighbourhoods rather than being everywhere. A change that made the values agree would mean one
        # of the two choices above had been silently adopted.
        f = fixture("wallisfill/stripes_w5_c0p25")
        a = f.arrays
        valid = a.invalid .== 0
        m = AutoRIFT._masked_boxmean(a.src, valid, 5)
        sd = AutoRIFT._masked_boxstd(a.src, valid, m, 5)

        differing = count(i -> isfinite(a.std[i]) && Float32(sd[i]) != a.std[i], eachindex(a.std))
        @test differing > 0                       # they do differ; if not, a choice changed
        # And the reference's own values are never negative under the square root, because it clips.
        @test all(v -> !isfinite(v) || v >= 0, a.std)

        # AutoRIFT.jl's is finite wherever it has a valid neighbourhood, which is the property that
        # matters downstream: a `NaN` divisor would propagate into the correlator.
        interior = AutoRIFT.dilate_within(valid, AutoRIFT.GAPFILL_REACH)
        @test all(i -> !interior[i] || isfinite(sd[i]), eachindex(sd))
    end

    @testset "wallis gap fill: filled positions, not filled values" begin
        # The fill *set* is deterministic and is asserted; the values are drawn and are not. Comparing
        # them would be comparing two random streams, and the plan records why AutoRIFT.jl keeps its own:
        # reproducibility is worth more than matching any single draw, and the reference cannot match
        # itself here either.
        for name in ("stripes", "flatpatch")
            f = fixture("wallisfill/$(name)_w5_c0p25")
            a = f.arrays
            valid = a.invalid .== 0
            out, v = AutoRIFT.wallis_gapfill(a.src, valid, 5, 0.25; rng = Random.Xoshiro(1))

            # Everything the filter kept is finite, and everything outside the domain is excluded. A
            # filled pixel is marked valid on both sides, which is the property that stops it masking
            # out its neighbours.
            @test all(i -> !v[i] || isfinite(out[i]), eachindex(out, v))
            @test count(v) > 0
            # Two runs with different seeds agree about *which* pixels are filled and disagree about
            # their values — the invariant that makes the set comparable and the values not.
            out2, v2 = AutoRIFT.wallis_gapfill(a.src, valid, 5, 0.25; rng = Random.Xoshiro(2))
            @test v == v2
            @test out != out2
        end
    end
end

# ---------------------------------------------------------------------------
# The Landsat 4/5 destripe filter
# ---------------------------------------------------------------------------

@testset "destripe: the rotated band mask" begin
    if !has_fixtures()
        @info "Fixture corpus absent; skipping the warpAffine comparison."
    else
        # `_rotate_bilinear` reproduces `cv2.warpAffine` of a `cv2.getRotationMatrix2D`, and the fixtures
        # record both the rotated float mask and the `== 1` selection the filter consumes. The selection is
        # what is asserted, because that is what the filter reads.
        #
        # **Counts cannot catch a wrong rotation direction.** A rotation is area-preserving, so the wrong
        # sign selects the same number of cells — 3,804 either way on the 120×160 case — with 3,120 of them
        # in different places. Only a positional comparison discriminates, which is why this compares the
        # masks rather than their sums.
        for shape in ("120x160", "121x161"),
            a in ("0p0", "8p13", "m8p13", "45p0", "90p0", "m90p0")

            f = fixture("warpaffine/band_$(shape)_a$(a)")
            ny, nx = size(f.arrays.src)
            got = AutoRIFT._rotate_bilinear(f.arrays.src, f.params.angle, (nx / 2, ny / 2))
            @test map(==(1.0f0), got) == (f.arrays.selected .!= 0)
            # The float mask as well as the selection, because the rejection multiplies by `1 - mask`
            # and so reads every partially covered cell, not only the fully covered ones.
            #
            # **Bitwise, on every angle and both axis parities.** `_rotate_bilinear` reproduces OpenCV's
            # fixed-point pipeline rather than approximating it with a `Float64` coordinate rounded once:
            # the column and row contributions are each rounded to 1/1024 (`AB_SCALE = 1 << 10`) and
            # accumulated as integers before the shift to the 5-bit interpolation index. Rounding the sum
            # instead leaves a coordinate within 1/1024 of a 1/64 boundary on the wrong side of the snap,
            # which is a whole quantum of 1/32 in the mask — 5 cells of 19,200 at 8.13 degrees and 2 at
            # 45. A tolerance here would hide that, so there is none.
            @test got == f.arrays.expected
        end
    end
end

@testset "destripe: the fixed-point interpolation is load-bearing" begin
    if !has_fixtures()
        @info "Fixture corpus absent; skipping."
    else
        # OpenCV rounds each source coordinate to 1/32 (`INTER_BITS = 5`) before interpolating, so a
        # coordinate within 1/64 of an integer snaps onto it and the neighbour's weight is exactly zero.
        # On a 0/1 mask read with `== 1` that decides membership: a cell at 0.993903 is excluded and one at
        # 1.0 is kept. This asserts the quantization is present by checking the case where it bites — an
        # odd-sized mask at 45°, where a plain `Float64` bilinear misses 60 of 3,720 cells.
        f = fixture("warpaffine/band_121x161_a45p0")
        ny, nx = size(f.arrays.src)
        got = AutoRIFT._rotate_bilinear(f.arrays.src, 45.0, (nx / 2, ny / 2))
        @test count(==(1.0f0), got) == f.params.selected_count
        @test count(==(1.0f0), got) == 3720
    end
end

@testset "destripe: the decline branch is not a pass-through" begin
    # A scene with no directional banding: the two band powers are comparable, the ratio test fails, and
    # the clamped image comes back. Asserting that it is *clamped* and not merely returned is the point —
    # the reference clamps before it decides (`autoRIFT.py:213-216`), so a declined scene still differs
    # from its input, and a gate that only checked "output == input on decline" would pass a filter that
    # skipped the clamp.
    img = 5 .* synthetic_texture((96, 96); seed = 3)
    mask = trues(96, 96)
    m = Destripe(; along_track = 71.6, cross_track = -20.2)
    out = destripe(img, mask, m)
    @test all(v -> abs(v) <= 3, out)
    @test any(v -> abs(v) == 3, out)             # the clamp actually bit
    @test out != Float32.(img)

    # Outside the valid domain the output is zero, never a fabricated value: the reference zeroes there and
    # a correlator must not see numbers where there was no data.
    partial = copy(mask)
    partial[1:10, :] .= false
    @test all(iszero, destripe(img, partial, m)[1:10, :])
end

@testset "destripe: geometry is an argument, and a bad one is rejected" begin
    # The angles are passed in rather than derived, which is what keeps the filter testable and lets the
    # orbit supply them later — `tools/golden/README.md` records why the orbit is the better source. A
    # non-finite angle would silently produce an all-zero band and a filter that never rejects anything,
    # so it is refused at construction.
    @test_throws "scan angles must be finite" Destripe(; along_track = NaN, cross_track = 0)
    @test_throws "scan angles must be finite" Destripe(; along_track = 0, cross_track = Inf)
    @test_throws "`band_half` must be positive" Destripe(; along_track = 0, cross_track = 0, band_half = 0)
    @test_throws "`clamp` must be positive" Destripe(; along_track = 0, cross_track = 0, clamp = 0)
    @test_throws "`ratio` must be >= 1" Destripe(; along_track = 0, cross_track = 0, ratio = 0.5)

    # A whole-image transform has no window, so it erodes no mask and widens no halo.
    @test AutoRIFT.filter_width(Destripe(; along_track = 0, cross_track = 0)) == 0
    m = Destripe(; along_track = 10, cross_track = -80)
    out, outmask = preprocess(synthetic_texture((64, 64); seed = 4), trues(64, 64), m)
    @test size(out) == (64, 64)
    @test all(outmask)
end

@testset "track_angles" begin
    # A displacement along +x only, square pixels: along-track is 0°, cross-track its perpendicular.
    along, cross = AutoRIFT.track_angles(1.0, 0.0; spacing = (1.0, 1.0))
    @test along == 0.0
    @test cross == 90.0

    # Along +y only: the division overflows to ±90° rather than branching, matching the reference's
    # own `atan` of a ratio (`autoRIFT.py:138-151`).
    along2, cross2 = AutoRIFT.track_angles(0.0, 1.0; spacing = (1.0, 1.0))
    @test along2 == 90.0
    @test cross2 == 0.0

    # A non-square pixel does not cancel out of the ratio: the same metre displacement reads as a
    # different angle once resampled onto an anisotropic grid.
    along3, _ = AutoRIFT.track_angles(1.0, 1.0; spacing = (1.0, 1.0))
    along4, _ = AutoRIFT.track_angles(1.0, 1.0; spacing = (2.0, 1.0))
    @test along3 != along4
    @test along3 ≈ 45.0

    # The two returned angles are perpendicular by construction, for any input.
    for (dx, dy) in ((3.0, -7.0), (-2.0, 5.0), (0.1, 0.1))
        a, c = AutoRIFT.track_angles(dx, dy; spacing = (30.0, -30.0))
        @test abs(abs(a - c) - 90.0) < 1e-9
    end
end

@testset "bytescale reproduces uniform_data_type" begin
    if !has_fixtures()
        @info "Fixture corpus absent; skipping the bytescale comparison."
    else
        # One level on a handful of pixels, not exact, and the reason is `numpy`'s summation order:
        # the mean and standard deviation are reductions over the whole image, so a different
        # accumulation order moves them in the last bits and moves whichever pixels sit nearest a
        # rounding boundary. Measured with the precision already matched — 1 pixel of 33,218 across
        # these six cases — so the budget below is the measurement plus room for one more, not a
        # tolerance chosen to make the test pass.
        differing = 0
        total = 0
        for shape in ("texture_64", "texture_129"),
            kind in ("nomask", "masked", "clipped")

            f = fixture("bytescale/$(shape)_$(kind)")
            a = f.arrays
            mine = bytescale(a.image, a.mask .!= 0)
            d = Int.(mine) .- Int.(a.scaled)
            # No pixel may be off by more than one level. A two-level difference would mean the
            # scale itself is wrong rather than a boundary being crossed, which is the failure this
            # is here to catch.
            @test maximum(abs, d) <= 1
            differing += count(!=(0), d)
            total += length(d)

            # Every case spans most of the range, so the agreement above is a statement about the
            # whole transform rather than about a narrow band of it.
            @test length(unique(mine)) > 180
        end
        @test differing <= 4
        @test differing / total < 1e-3

        # The clip runs before the round, so the top of the plus-or-minus-three-sigma window lands
        # on 255 rather than wrapping through 256 to 0. A pixel far above the window is the
        # discriminating case: rounding first would report it as no data.
        img = fill(0.0f0, 8, 8)
        img[1, 1] = 1.0f0
        img[2, 2] = 1.0f6
        b = bytescale(img, trues(8, 8))
        @test b[2, 2] == 0xff
    end

    # A masked pixel is zero whatever it held, and the statistics ignore it — so a wild value
    # under the mask cannot move the scale of everything else.
    img = Float32.(reshape(1:100, 10, 10))
    mask = trues(10, 10)
    mask[1, 1] = false
    wild = copy(img)
    wild[1, 1] = 1.0f9
    @test bytescale(wild, mask) == bytescale(img, mask)
    @test bytescale(wild, mask)[1, 1] == 0x00

    # A `NaN` under the mask is the production shape — `highpass!` writes one where it declines a
    # pixel — and must be treated the same as any other masked value rather than poisoning the mean.
    holed = copy(img)
    holed[1, 1] = NaN32
    @test bytescale(holed, mask) == bytescale(img, mask)

    @test_throws "must share axes" bytescale(img, trues(10, 9))
    @test_throws "at least two valid pixels" bytescale(img, falses(10, 10))
    @test_throws "carries no texture" bytescale(fill(3.0f0, 8, 8), trues(8, 8))
end
