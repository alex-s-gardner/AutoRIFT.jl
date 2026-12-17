using AutoRIFT: ImagePair, gridpoints, params, scatter, issearchable,
                chip_bounds, search_bounds, Highpass, Wallis, WallisHighpass, NoPreprocess, Deramp, extent,
                autorift

@testset "filter_reach is the measured reach" begin
    # The trait exists to size a block's halo, so it has to equal what the filter actually needs
    # rather than what its window width suggests. Measured here by filtering a padded block and
    # finding the smallest pad whose interior matches a whole-image filter bit for bit.
    #
    # For most methods the trait is the measured reach exactly. `Wallis` is the exception and is
    # checked as a bound: a halo wider than a filter needs changes no answer, so a trait that
    # over-declares is sound while one that under-declares is silently wrong at every block edge.
    n = 512
    img = synthetic_texture(n; seed = 1)
    mask = trues(n, n)
    rows, cols = 200:300, 150:250

    function measured_reach(m)
        whole, = AutoRIFT.preprocess(img, mask, m)
        for pad in 0:24
            rr = (first(rows) - pad):(last(rows) + pad)
            cc = (first(cols) - pad):(last(cols) + pad)
            block, = AutoRIFT.preprocess(img[rr, cc], mask[rr, cc], m)
            inner = block[(pad + 1):(length(rr) - pad), (pad + 1):(length(cc) - pad)]
            all(isequal.(inner, whole[rows, cols])) && return pad
        end
        return -1                      # no finite reach found within the search
    end

    for w in (5, 9, 21)
        # One convolution, so the reach is exactly the kernel half-width.
        @test AutoRIFT.filter_reach(Highpass(w)) == measured_reach(Highpass(w))

        # `Wallis` divides by `sqrt(E[x²] - E[x]²)`, and both terms are single windows of the raw
        # image, so its output reaches only the half-width. What reaches twice as far is the
        # *exclusion* of a pixel whose own local mean is not finite — a window of a window — which a
        # gapless probe cannot exhibit. So the trait over-declares here, deliberately and *strictly*:
        # asserting the inequality rather than an equality is what says the looseness is intended, and
        # pinning the measurement is what stops either side drifting.
        @test measured_reach(Wallis(; width = w)) == w ÷ 2
        @test AutoRIFT.filter_reach(Wallis(; width = w)) > measured_reach(Wallis(; width = w))
        @test AutoRIFT.filter_reach(Wallis(; width = w)) ==
              2 * AutoRIFT.filter_reach(Highpass(w))
        # `WallisHighpass` takes a box mean of a box mean, so its output reaches two half-widths, and the
        # trait is that reach.
        @test measured_reach(WallisHighpass(; width = w)) == 2 * (w ÷ 2)
        @test AutoRIFT.filter_reach(WallisHighpass(; width = w)) == measured_reach(WallisHighpass(; width = w))
    end

    # The derivative filters are a single convolution, so their reach is the kernel half-width.
    # `Laplacian` takes decibels first, but that step is pointwise and so adds nothing.
    for w in (5, 9)
        for m in (Sobel(; width = w), Laplacian(; width = w))
            @test AutoRIFT.filter_reach(m) == measured_reach(m)
        end
    end

    # Windowless methods reach nothing.
    @test AutoRIFT.filter_reach(NoPreprocess()) == 0
    @test AutoRIFT.filter_reach(Decibel()) == 0

    # `Deramp` estimates from the whole image, so no halo makes a block agree with the scene. A
    # negative reach says "not blockwise-reproducible" rather than naming a large number that would
    # merely be less wrong.
    @test AutoRIFT.filter_reach(Deramp()) < 0
    # `Destripe` is the same answer for the same reason, and it is the one that cannot be measured by
    # padding: its band-reject verdict comes from the whole image's spectrum, so a window's own
    # spectrum gives a different verdict and the output differs *everywhere*, not near an edge. A
    # reach of 0 — which `filter_width ÷ 2` yields, since the filter has no window — would make the
    # blocked path accept it and destripe every block against its own spectrum.
    @test AutoRIFT.filter_reach(Destripe(; along_track = 71.6, cross_track = -20.2)) < 0
    # And every other method returns something usable as a width, so a caller checking the sign has
    # a complete answer. Asserted across the whole set rather than for `Deramp` alone: the negative
    # value is a second kind of answer from one function, and the guard below is what stops it being
    # added to a correlation extent to give a halo *shorter* than the correlation itself.
    for m in (NoPreprocess(), Decibel(), Highpass(5), Wallis(; width = 5),
              WallisGapfill(; width = 5), Sobel(; width = 5), Laplacian(; width = 5))
        @test AutoRIFT.filter_reach(m) >= 0
    end

    @testset "WallisGapfill reaches far past its window, but finitely" begin
        # Its reach is set by a *decision* rather than by a window: an invalid pixel is an interior
        # gap only if real data lies within `GAPFILL_REACH`, so influence travels that far plus the
        # dilation and the Wallis window. The declared reach must bound that, because a halo that is
        # too small makes a blocked run silently wrong.
        #
        # The gap below is deliberately deeper than `2 * GAPFILL_REACH`, so its centre is beyond
        # reach of data while its edges are within: the threshold then genuinely discriminates
        # across the probe region. A benign layout measures a reach of zero and passes vacuously,
        # which is the trap this construction avoids.
        m = WallisGapfill(; width = 5)
        reach = AutoRIFT.filter_reach(m)
        @test reach > AutoRIFT.filter_reach(Wallis(; width = 5))
        @test reach >= AutoRIFT.GAPFILL_REACH

        gn = 400
        gimg = synthetic_texture(gn; seed = 3) .* 2000.0f0 .+ 500.0f0
        gmask = trues(gn, gn)
        deep = 2 * ceil(Int, AutoRIFT.GAPFILL_REACH) + 20
        gmask[100:(100 + deep), :] .= false

        # Probe rows straddling the verdict boundary, which sits `GAPFILL_REACH` into the gap:
        # nearer the edge the pixel is filled, deeper in it is excluded.
        boundary = 100 + ceil(Int, AutoRIFT.GAPFILL_REACH)
        prow = (boundary - 5):(boundary + 5)
        pcol = 200:220
        whole_out, whole_v = AutoRIFT.wallis_gapfill(gimg, gmask, 5, 0.25;
                                                    rng = Random.Xoshiro(1))
        # The layout has teeth only if both verdicts appear in the probe.
        @test any(whole_v[prow, pcol])
        @test !all(whole_v[prow, pcol])

        # The validity verdict is what the halo has to reproduce; the filled values themselves are
        # drawn from the generator and so cannot match a differently-sized block's draw.
        function reach_of_verdict()
            for pad in 0:(reach + 20)
                rr = (first(prow) - pad):(last(prow) + pad)
                cc = (first(pcol) - pad):(last(pcol) + pad)
                (first(rr) < 1 || first(cc) < 1 || last(rr) > gn || last(cc) > gn) && return -1
                _, bv = AutoRIFT.wallis_gapfill(gimg[rr, cc], gmask[rr, cc], 5, 0.25;
                                                rng = Random.Xoshiro(1))
                inner = bv[(pad + 1):(length(rr) - pad), (pad + 1):(length(cc) - pad)]
                inner == whole_v[prow, pcol] && return pad
            end
            return -1
        end
        measured = reach_of_verdict()
        @test measured >= 0                       # a finite reach exists at all
        @test measured <= reach                   # and the declared value bounds it
    end
    grid = gridpoints((n, n), 32; chip_size = 32, search_radius = 25)
    @test_throws "no halo fixes that" AutoRIFT.halo(
        grid, params(; preprocess = :deramp, similarity = :coherence), (n, n))
    # Both entry points, and for `Destripe` as well: a caller sizing a block ahead of a run asks
    # `halo(p)`, and a reach that leaked through either form would be added to a correlation extent
    # and silently accepted.
    for p in (params(; preprocess = Destripe(; along_track = 71.6, cross_track = -20.2)),
              params(; preprocess = :deramp, similarity = :coherence))
        @test_throws "no halo fixes that" AutoRIFT.halo(p)
    end
end

@testset "halo is the sum of the reaches, not the largest" begin
    # Each stage acts on the previous one's output, so the correlation reach and the filter's
    # half-width compose. A halo taking the maximum would leave every pixel within
    # `filter_width ÷ 2` of the read edge filtered over a truncated window.
    n = 512
    grid = gridpoints((n, n), 32; chip_size = 32, search_radius = 25)

    # `_pass_geometry`'s pad is chip/2 + radius + ceil(prior) plus the reference's 2-pixel slack.
    # Measured on the widest level's points rather than on `grid`: a level sets its own chip size,
    # so the grid's is not what the reach is built from. Holding `chip_size_max` at the grid's own
    # chip size is what keeps this testset about the *filter* term.
    p0 = params(; preprocess = :none, chip_size = 32, chip_size_max = 32, search_radius = 25)
    pad = AutoRIFT._pass_geometry(AutoRIFT._worst_level_points(grid, p0), (n, n))[3]
    @test AutoRIFT.halo(grid, p0, (n, n)) == pad

    # Same geometry throughout, varying only the filter, so each difference from `pad` is the
    # filter's reach and nothing else.
    filtered(m, w) = AutoRIFT.halo(grid, params(; preprocess = m, filter_width = w,
                                                chip_size = 32, chip_size_max = 32,
                                                search_radius = 25), (n, n))
    grew(m, w, by) = filtered(m, w) == extent((pad.X + by, pad.Y + by))

    # A 5-wide highpass adds 2 in each direction; a 21-wide one adds 10.
    @test grew(:highpass, 5, 2)
    @test grew(:highpass, 21, 10)

    # And `Wallis` adds twice that, because its window is applied twice. Taking `filter_width ÷ 2`
    # here would under-halo every block by half the filter's reach.
    @test grew(:wallis, 5, 4)
    @test grew(:wallis, 21, 20)

    # A wider search radius widens the halo through the correlation term.
    wide = gridpoints((n, n), 32; chip_size = 32, search_radius = 40)
    hw, hn = AutoRIFT.halo(wide, params(), (n, n)), AutoRIFT.halo(grid, params(), (n, n))
    @test hw.X > hn.X && hw.Y > hn.Y
end

@testset "halo covers every level, not the grid as supplied" begin
    # A level sets its own chip size and floors the radii, so the grid's own fields are not what
    # any pass runs. Measured against what each level actually asks `_pass_geometry` for: a halo
    # short of that reads too little, and the answers along a block's internal edges are wrong
    # rather than missing.
    n = 1024
    imagesize = (n, n)

    function widest_level_pad(grid, p)
        worst = (0, 0)
        for cs in AutoRIFT.chip_sizes(p)
            lp = AutoRIFT._level_points(grid, p, cs, trues(size(grid)))
            pad = AutoRIFT._pass_geometry(scatter(lp), imagesize)[3]
            worst = (max(worst[1], pad.X), max(worst[2], pad.Y))
        end
        return worst
    end

    # `chip_size_max` sets the reach however the caller sized the grid. A grid built at the base
    # chip size against a 4x larger maximum is the case that breaks: its own geometry implies a
    # halo 46 px per axis short of what the coarsest level reaches.
    p = params(; chip_size = 32, chip_size_max = 128, grid_spacing = 32, search_radius = 25)
    for gridchip in (32, 64, 128)
        grid = gridpoints(imagesize, 32; chip_size = gridchip, search_radius = 25)
        w = AutoRIFT.filter_reach(p.preprocess)
        need = widest_level_pad(grid, p) .+ w
        h = AutoRIFT.halo(grid, p, imagesize)
        @test h.X >= need[1] && h.Y >= need[2]
    end

    # `sanitize!` floors a searched point's radius at `min_search_radius`, so a grid whose radii
    # sit below the floor is searched wider than it asks for.
    tight = params(; chip_size = 32, chip_size_max = 32, grid_spacing = 32,
                   search_radius = 3, min_search_radius = 6)
    grid = gridpoints(imagesize, 32; chip_size = 32, search_radius = 3)
    h = AutoRIFT.halo(grid, tight, imagesize)
    need = widest_level_pad(grid, tight) .+ AutoRIFT.filter_reach(tight.preprocess)
    @test h.X >= need[1] && h.Y >= need[2]

    # **The pads above are measured on the caller's grid, and a decimated level does not run on it.**
    # `_decimate_level` gives a coarse node `windowmax(radius, stride) + windowrange(prior, stride)` — the
    # widest radius in its cell plus the spread of that cell's priors, because points with different
    # priors search around different centres. Neither term is in the grid's own `radius_x`, so a halo
    # derived from it is short by the prior spread. On the golden NISAR L1 case that was 396 px, and a
    # block whose window falls short reads padding where an untiled run read scene.
    #
    # Asserted through `_decimate_level` itself rather than against a formula, so the two cannot drift.
    function widest_decimated_pad(grid, p)
        worst = (0, 0)
        for cs in AutoRIFT.chip_sizes(p)
            dec = AutoRIFT._level_decimation(p, cs)
            dec == 1 && continue
            sub = AutoRIFT._decimate_level(grid, trues(size(grid)), dec, nothing)
            isnothing(sub) && continue
            lp = AutoRIFT._level_points(sub.grid, p, cs, sub.wanted)
            pad = AutoRIFT._pass_geometry(scatter(lp), imagesize)[3]
            worst = (max(worst[1], pad.X), max(worst[2], pad.Y))
        end
        return worst
    end

    # A grid whose priors vary across it is what makes the spread non-zero; a uniform one cannot show it.
    nvary = 32
    pv = params(; chip_size = 32, chip_size_max = 128, grid_spacing = 32, search_radius = 25)
    base = gridpoints(imagesize, 32; chip_size = 32, search_radius = 25)
    ng = size(base)
    varied = AutoRIFT.rebuild(base;
        dx_prior = [40.0 * sinpi(i / 7) for i in 1:ng[1], _ in 1:ng[2]],
        dy_prior = [30.0 * cospi(j / 5) for _ in 1:ng[1], j in 1:ng[2]])
    dneed = widest_decimated_pad(varied, pv) .+ AutoRIFT.filter_reach(pv.preprocess)
    hv = AutoRIFT.halo(varied, pv, imagesize)
    @test dneed[1] > widest_level_pad(varied, pv)[1]        # the decimation really does inflate
    @test hv.X >= dneed[1] && hv.Y >= dneed[2]

    # The grid `autorift` builds for itself already carries the largest chip size, so the chip-size and
    # radius corrections above do not widen it — those are for caller-supplied grids. What does widen it
    # is the cell-centre offset and the decimation inflation, and the halo covers both.
    pd = params()
    gd = AutoRIFT._build_grid(imagesize, pd)
    hd = AutoRIFT.halo(gd, pd, imagesize)
    w = AutoRIFT.filter_reach(pd.preprocess)
    ox, oy = AutoRIFT._level_centre_offset(pd)
    gpad = AutoRIFT._pass_geometry(scatter(gd), imagesize)[3]
    @test hd.X >= gpad.X + w + ox && hd.Y >= gpad.Y + w + oy
    dd = widest_decimated_pad(gd, pd) .+ w
    @test hd.X >= dd[1] && hd.Y >= dd[2]

    # The offset is a real widening at the defaults, not a no-op the bounds above would also pass with.
    @test all(AutoRIFT._level_centre_offset(pd) .> 0)

    # A single-level run decimates nothing, so there is no offset to cover.
    flat_p = params(; chip_size = 32, chip_size_max = 32, grid_spacing = 32, search_radius = 25)
    @test AutoRIFT._level_centre_offset(flat_p) == (0, 0)
end

@testset "blocks partition the grid and read what they need" begin
    n = 1024
    p = params(; chip_size = 32, search_radius = 25)
    grid = gridpoints((n, n), 32; chip_size = 32, search_radius = 25)
    nr, nc = size(grid)
    flat = scatter(grid)
    lin = LinearIndices((nr, nc))

    # In pixels, at `grid_spacing = 32`: sizes that divide the grid evenly, sizes that do not, and
    # sizes covering the whole grid at once. Every one is at least the halo — `block_layout` rejects a
    # smaller block, so a size below it would test the throw rather than the partition.
    for bs in ((256, 256), (224, 160), (192, 352), (32nr, 32nc), (64nr, 64nc))
        layout = AutoRIFT.block_layout(grid, p, (n, n), bs)
        @test length(layout) >= 1

        # Every grid point is written by exactly one block. This is what makes assembly a copy:
        # no point computed twice, none left out, so there is nothing to blend or average.
        written = zeros(Int, nr, nc)
        for b in layout.blocks
            written[b.grid_rows, b.grid_cols] .+= 1
        end
        @test all(==(1), written)

        for b in layout.blocks
            # Read windows are clipped to the scene, never outside it.
            @test first(b.read_rows) >= 1 && last(b.read_rows) <= n
            @test first(b.read_cols) >= 1 && last(b.read_cols) <= n

            # And the halo is *sufficient*: every pixel a point in this block would read in an
            # untiled run lies inside the block's read window. Both windows matter — the chip
            # comes from the secondary and is offset by the prior, the search window from the
            # reference — and an under-computed halo shows up here rather than as a wrong answer
            # much later. Clipped at the scene edge, since an untiled run cannot read there either.
            for j in b.grid_cols, i in b.grid_rows
                idx = lin[i, j]
                issearchable(flat, idx) || continue
                crows, ccols = chip_bounds(flat, idx)
                srows, scols = search_bounds(flat, idx)
                for (rows, cols) in ((crows, ccols), (srows, scols))
                    @test max(first(rows), 1) >= first(b.read_rows)
                    @test min(last(rows), n) <= last(b.read_rows)
                    @test max(first(cols), 1) >= first(b.read_cols)
                    @test min(last(cols), n) <= last(b.read_cols)
                end
            end
        end
    end

    # One block covering the whole grid writes every point, which is what makes the single-block
    # case the untiled computation.
    #
    # Its read window is the grid's own span grown by the halo — *not* the whole scene, because
    # `gridpoints` insets by a margin so no point sits at the image edge (`src/points.jl:244`).
    # The window still contains every pixel any point reads, which the loop above asserted; a
    # block that read the full scene would merely read more than it needs.
    whole = only(AutoRIFT.block_layout(grid, p, (n, n), (n, n)).blocks)
    @test whole.grid_rows == 1:nr && whole.grid_cols == 1:nc
    hx, hy = AutoRIFT.halo(grid, p, (n, n))
    r0 = max(floor(Int, minimum(grid.y)) - hy, 1)
    r1 = min(ceil(Int, maximum(grid.y)) + hy, n)
    c0 = max(floor(Int, minimum(grid.x)) - hx, 1)
    c1 = min(ceil(Int, maximum(grid.x)) + hx, n)
    @test whole.read_rows == r0:r1
    @test whole.read_cols == c0:c1
end

@testset "a block smaller than its halo is an error" begin
    n = 512
    p = params(; chip_size = 32, search_radius = 25)
    grid = gridpoints((n, n), 32; chip_size = 32, search_radius = 25)

    # Such a block is almost entirely overlap, so it defeats the purpose rather than merely
    # costing something. Named as a configuration error, with the minimum stated, rather than
    # silently widened — a caller who asked for a block size to bound memory needs to know the
    # request could not be honoured.
    @test_throws "smaller than the" AutoRIFT.block_layout(grid, p, (n, n), (16, 16))
    @test_throws "Use at least" AutoRIFT.block_layout(grid, p, (n, n), (16, 16))

    @test_throws "must be positive in both axes" AutoRIFT.block_layout(grid, p, (n, n), (0, 8))
    @test_throws "must be positive in both axes" AutoRIFT.block_layout(grid, p, (n, n), (8, -1))
end

@testset "block_size_for is a multiple of the halo, floored" begin
    # The rule is `BLOCK_HALO_MULTIPLE` times the halo per axis, floored at `BLOCK_FLOOR` and clamped to
    # the scene, fitted to `tools/golden/block_optimum.jl`'s sweep of all 22 golden cases under the
    # objective `tools/golden/block_budget.jl` scores — least wall clock among the arms whose peak fits
    # 16 GiB. Each property is asserted on the configuration that isolates it.
    n = 4096
    p = params(; chip_size = 32, chip_size_max = 32, grid_spacing = 16, search_radius = 25)
    h = AutoRIFT.halo(p)

    # The floor binds on a narrow halo, which is every optical configuration: twice 82 px is well under
    # 1024, so the floor is what the caller gets and it is a legal block.
    small = AutoRIFT.block_size_for(p, (n, n))
    @test h.X < AutoRIFT.BLOCK_FLOOR && h.Y < AutoRIFT.BLOCK_FLOOR
    @test small.X == AutoRIFT.BLOCK_FLOOR && small.Y == AutoRIFT.BLOCK_FLOOR
    @test_nowarn AutoRIFT.block_layout(gridpoints((n, n), 16; chip_size = 32, search_radius = 25),
                                       p, (n, n), (small.X, small.Y))

    # The halo binds once twice it exceeds the floor, which is the geogrid regime. Always at least the
    # halo, or `block_layout` rejects the block outright.
    wide = params(; chip_size = 768, chip_size_max = 768, grid_spacing = 120, search_radius = 1000)
    hw = AutoRIFT.halo(wide)
    bw = AutoRIFT.block_size_for(wide, (20000, 20000))
    @test AutoRIFT.BLOCK_HALO_MULTIPLE * hw.X > AutoRIFT.BLOCK_FLOOR
    @test bw.X >= hw.X && bw.Y >= hw.Y
    @test bw.X == AutoRIFT.BLOCK_HALO_MULTIPLE * hw.X
    @test bw.Y == AutoRIFT.BLOCK_HALO_MULTIPLE * hw.Y

    # Never larger than the scene: a block wider than the image is the untiled path wearing a label.
    @test AutoRIFT.block_size_for(wide, (2048, 2048)).X <= 2048

    # Chunk alignment, so a read starts and ends where the storage does.
    aligned = AutoRIFT.block_size_for(p, (n, n); chunk = (256, 128))
    @test aligned.Y % 256 == 0 && aligned.X % 128 == 0

    # **The block follows the halo's aspect rather than being square, and is not its transpose.** A
    # square block on a 2:1 halo clears the wide axis and over-provisions the narrow one twofold; a
    # transposed one is below the halo on the wide axis, which `block_layout` then rejects. Neither is
    # visible on the square halo every optical configuration has, so it is asserted here — on a halo wide
    # enough that the floor does not flatten the aspect.
    aniso = params(; chip_size = (64, 16), chip_size_max = (64, 16), grid_spacing = (16, 16),
                   search_radius = (3000, 1100))
    ha = AutoRIFT.halo(aniso)
    @test ha.X > 2 * ha.Y                                  # the configuration does what it claims
    @test AutoRIFT.BLOCK_HALO_MULTIPLE * ha.Y > AutoRIFT.BLOCK_FLOOR   # both axes clear the floor
    ba = AutoRIFT.block_size_for(aniso, (8192, 8192))
    @test ba.X > ba.Y
    @test ba.X >= ha.X && ba.Y >= ha.Y                     # a transpose would fail this
    @test isapprox(ba.X / ba.Y, ha.X / ha.Y; rtol = 0.25)

    # **The floor applies per axis, so it flattens the aspect on a halo whose narrow axis is below it.**
    # That is intended and not a transpose bug: the narrow axis is raised to the floor while the wide one
    # follows the halo, because the floor exists to stop a block being small in absolute terms — where
    # read amplification dominates — and that argument is per axis.
    narrow = params(; chip_size = (64, 16), chip_size_max = (64, 16), grid_spacing = (16, 16),
                    search_radius = (1500, 500))
    hn = AutoRIFT.halo(narrow)
    bn = AutoRIFT.block_size_for(narrow, (8192, 8192))
    @test AutoRIFT.BLOCK_HALO_MULTIPLE * hn.Y < AutoRIFT.BLOCK_FLOOR
    @test bn.Y == AutoRIFT.BLOCK_FLOOR
    @test bn.X == AutoRIFT.BLOCK_HALO_MULTIPLE * hn.X
    @test bn.X / bn.Y < hn.X / hn.Y                        # flattened, deliberately

    # The size it picks is one `block_layout` accepts on a real grid, and divides it into more than one
    # block — the whole point of returning a size rather than nothing.
    grid = gridpoints((n, n), 16; chip_size = 32, search_radius = 25)
    bs = AutoRIFT.block_size_for(grid, p, (n, n))
    layout = AutoRIFT.block_layout(grid, p, (n, n), (bs.X, bs.Y))
    @test length(layout.blocks) > 1
end

@testset "a block size is a pair at every entry point" begin
    # A scalar is refused rather than read as square, because a full-width band costs halo on two
    # sides where a square block pays four. Asserted on the two public functions as well as on the
    # keyword: they take the size directly, so nothing else would stop `extent` from reading a
    # scalar as square there — the opposite of what the keyword promises.
    n = 512
    p = params(; chip_size = 32, search_radius = 25)
    grid = gridpoints((n, n), 32; chip_size = 32, search_radius = 25)
    raw = ImagePair(synthetic_texture(n; seed = 1), synthetic_texture(n; seed = 2))

    @test_throws "scalar is not accepted" AutoRIFT.block_layout(grid, p, (n, n), 256)
    @test_throws "scalar is not accepted" AutoRIFT.correlate_tiled(raw, grid, p, 256)
    @test_throws "scalar is not accepted" autorift(raw.reference, raw.secondary;
                                                  process_block_size = 256)

    # A plain tuple and an `Extent` are the same request, and both name the same halo.
    a = AutoRIFT.block_layout(grid, p, (n, n), (256, 256))
    b = AutoRIFT.block_layout(grid, p, (n, n), extent((X = 256, Y = 256)))
    @test length(a) == length(b)
    @test a.halo === b.halo

    # The positional four-argument form, which takes the block size as a plain `Tuple{Int,Int}` and
    # must normalize it like every other entry point. It had not been exercised: `_run` dispatches on
    # `Extent`, so the unconverted tuple reached it as a `MethodError` on an internal function. This
    # is the form the trimmed binary calls, and there a `MethodError` has no method table to print
    # from — it recursed inside Julia's error printer and spun at 100% CPU rather than failing, so the
    # break read as a hung correlation. Equality against the unblocked run is what pins it.
    blocked = autorift(raw.reference, raw.secondary, p, (256, 256))
    whole = autorift(raw.reference, raw.secondary, p)
    @test all(isequal.(blocked.dx, whole.dx))
    @test all(isequal.(blocked.dy, whole.dy))
    @test all(isequal.(blocked.correlation, whole.correlation))
end

@testset "a blocked run equals an untiled one" begin
    # The gate the whole feature rests on. Blocking changes where the work happens, not what is
    # computed, so anything short of equality on every field is a defect rather than a tolerance to
    # widen. Everything below shares one process, so FFTW wisdom is fixed across the comparison.
    # Large enough, at this spacing, that the coarse grid clears the outlier filter's window — so
    # the coarse gate, its dilation and its resample are all genuinely exercised rather than
    # short-circuited by the small-grid fallback.
    # Sized so the sparse coarse grid clears the outlier filter's window: the coarse pass samples
    # every `coarse_stride * oversample` points of the level grid, so the scene has to be several
    # times that across before the gate runs at all. 1024 leaves only 7 sparse points against a
    # 9-wide window, which takes the small-grid fallback and exercises none of this.
    n = 1536
    ref, sec = split_pair(n)

    # The feature seam sits at pixel `n / 2`, so a block boundary at half the grid's width falls on
    # the discontinuity — the case an under-computed halo fails and a boundary in flat texture would
    # not.
    base = params(; chip_size = 32, chip_size_max = 32, grid_spacing = 16, search_radius = 12)
    pair0 = AutoRIFT._prepare(ImagePair(ref, sec), base)
    grid0 = AutoRIFT._build_grid(size(pair0), base)
    @test size(grid0) == (93, 93)
    # The coarse grid really does clear the filter's window, so the gate is exercised.
    @test !isnothing(AutoRIFT._coarse_points(
        AutoRIFT._level_points(grid0, base, AutoRIFT.extent(32), trues(size(grid0))),
        base, AutoRIFT.extent(32)))

    for (tag, p) in ("default" => base,
                     "wallis" => params(; chip_size = 32, chip_size_max = 32, grid_spacing = 16,
                                        search_radius = 12, preprocess = :wallis,
                                        filter_width = 5),
                     "multi-level" => params(; chip_size = 32, chip_size_max = 64,
                                             grid_spacing = 16, search_radius = 12),
                     "threaded" => params(; chip_size = 32, chip_size_max = 32, grid_spacing = 16,
                                          search_radius = 12, threaded = true))
        # Each driver takes the pair it is defined on: `correlate_multichip` a filtered scene, and
        # `correlate_tiled` the raw one, which it filters per block. That asymmetry is the feature —
        # a blocked run never forms a filtered scene — so the comparison has to respect it.
        raw = ImagePair(ref, sec)
        pair = AutoRIFT._prepare(raw, p)
        grid = AutoRIFT._build_grid(size(raw), p)
        AutoRIFT._warm_grid_plans(grid, p)
        untiled = AutoRIFT.correlate_multichip(pair, grid, p)

        # In pixels, at `grid_spacing = 16` over a 93-point grid. 752 columns puts a boundary at the
        # feature seam; the next two do not divide the grid evenly; one block covering everything must
        # agree with the whole-scene path trivially; and 128 pixels makes many more blocks than there
        # are threads — the case that catches a threaded run sharing one buffer set across them.
        for bs in ((1488, 752), (1488, 400), (320, 320), (208, 704), (1488, 1488), (128, 128))
            assert_same_result(untiled, AutoRIFT.correlate_tiled(raw, grid, p, bs),
                               "$tag, block $bs")
        end
    end
end

@testset "a blocked run equals an untiled one on a grid that starts part-way along its lattice" begin
    # The coarse passes sample at lattice positions set by the grid's origin rather than by its first
    # point, so the blocks must restrict onto those positions too. An origin that is a multiple of
    # every level stride but not of the sparse stride moves every coarse sample point.
    n = 1536
    ref, sec = split_pair(n)
    p = params(; chip_size = 32, chip_size_max = 64, grid_spacing = 16, search_radius = 12)
    raw = ImagePair(ref, sec)
    pair = AutoRIFT._prepare(raw, p)
    grid = AutoRIFT.rebuild(AutoRIFT._build_grid(size(raw), p); origin = (6, 10))
    AutoRIFT._warm_grid_plans(grid, p)
    untiled = AutoRIFT.correlate_multichip(pair, grid, p)
    # The origin moves the points the coarse pass samples, which is what the blocks must follow.
    level = AutoRIFT._level_points(grid, p, AutoRIFT.extent(32), trues(size(grid)))
    moved = AutoRIFT._coarse_points(level, p, AutoRIFT.extent(32))
    still = AutoRIFT._coarse_points(AutoRIFT.rebuild(level; origin = (0, 0)), p, AutoRIFT.extent(32))
    @test moved.rows != still.rows && moved.cols != still.cols
    for bs in ((1488, 752), (320, 320), (128, 128))
        assert_same_result(untiled, AutoRIFT.correlate_tiled(raw, grid, p, bs), "origin (6, 10), block $bs")
    end
end

@testset "a blocked run equals an untiled one on a caller-supplied grid" begin
    # The production path: a grid the caller built, at a chip size below `chip_size_max`. The halo
    # has to be sized by what the levels run rather than by what this grid carries, so this is the
    # configuration that fails when it is not — and the one the earlier verification missed.
    n = 1024
    ref, sec = split_pair(n)
    p = params(; chip_size = 32, chip_size_max = 128, grid_spacing = 16, search_radius = 12)
    raw = ImagePair(ref, sec)
    pair = AutoRIFT._prepare(raw, p)

    # Built at the base chip size, not at `chip_size_max`: the halo must cover chip 128 anyway,
    # because that is what the coarsest level runs these points at.
    grid = gridpoints(size(raw), 16; chip_size = 32, search_radius = 12)
    AutoRIFT._warm_grid_plans(grid, p)
    untiled = AutoRIFT.correlate_multichip(pair, grid, p)
    for bs in ((480, 240), (272, 272))
        assert_same_result(untiled, AutoRIFT.correlate_tiled(raw, grid, p, bs),
                           "caller grid, block $bs")
    end
end

@testset "a block reaching past its own read window is reported" begin
    # `block_layout` sizes a window to cover every point's reach, so this condition means the pass reaches
    # further than the layout was built from — which `track!` absorbs by zero-padding, correlating against
    # padding where a whole-scene run had imagery. Silent otherwise, and wrong at a real point.
    #
    # A warning rather than an error, and that is a judgement: every geogrid case reaches it, so throwing
    # would take the blocked path from inexact to unusable on exactly the cases that need it. The predicate
    # is tested here; `_run_one_block!` is what warns, once per session.
    pts = gridpoints((256, 256), 32; chip_size = 16, search_radius = 8)
    scene = (256, 256)
    shortfall(b) = AutoRIFT._block_window_shortfall(b.read_rows, b.read_cols,
                                                    AutoRIFT._block_points(pts, b), scene)

    # Reach per point is `chip ÷ 2 + radius + 2` = 18 px, and points sit at 16, 48, 80, ... so a window
    # inset from the scene leaves the ones near its edge short.
    inner = AutoRIFT.Block(1:size(pts, 1), 1:size(pts, 2), 100:160, 100:160)
    @test shortfall(inner) > 0

    # The same shortfall against the scene's own edge is not reported: an untiled run pads there too, so
    # the two agree. This is what stops it firing on every edge block of every layout.
    @test shortfall(AutoRIFT.Block(1:size(pts, 1), 1:size(pts, 2), 1:256, 1:256)) == 0

    # A block with nothing to read has nothing to check.
    @test shortfall(AutoRIFT.Block(1:1, 1:1, 1:0, 1:0)) == 0

    # A point whose own coordinate is outside the window is positionless, not short of halo — the geogrid
    # fill case `dev/plan-16gib.md` records, where skipping it is the right answer and the whole-scene run
    # is the questionable one. Reporting those would bury a real shortfall of a few hundred pixels under a
    # spurious one of tens of thousands, so they are excluded.
    far = AutoRIFT.Block(1:2, 1:2, 240:256, 240:256)
    @test shortfall(far) == 0

    # Every layout this package builds is clean, which is what makes the condition a finding rather than
    # routine — a rotated grid and a full-width band included.
    p = params(; chip_size = 32, chip_size_max = 32, grid_spacing = 16, search_radius = 12)
    grid = gridpoints((512, 512), 16; chip_size = 32, search_radius = 12)
    for bs in ((320, 320), (208, 704), (128, 128))
        layout = AutoRIFT.block_layout(grid, p, (512, 512), bs)
        @test all(b -> AutoRIFT._block_window_shortfall(
            b.read_rows, b.read_cols, AutoRIFT._block_points(grid, b), (512, 512)) == 0,
            layout.blocks)
    end
end

@testset "a blocked run equals an untiled one at preprocess = :none" begin
    # The configuration every other equality testset here misses, and the one every golden end-to-end
    # run uses: the reference filters before its correlator, so the comparison feeds a pair that is
    # already high-passed and `preprocess = :none`. `NoPreprocess` is also the only method whose
    # `_prepare_block` hands the pass its block's *raw* buffers rather than a filtered copy of them, so
    # it is the only one where a blocked run reads and writes the same arrays.
    #
    # Two ways a check here passes without testing anything, and both have to be excluded:
    #
    #   * **`:none` over raw texture measures zero points.** Nothing high-passes it, so every level is
    #     rejected for incoherence and two all-`NaN` fields compare equal under `isequal`. Hence the
    #     high-pass below, and the point-count assertion.
    #   * **A pair with no non-finite value never reaches the substitution.** `_prepare` replaces
    #     non-finite pixels with zero and a blocked run must do the same to its buffer, which an input
    #     carrying none cannot distinguish. Returning the raw pair without substituting passes every
    #     other arm here and loses 122 of 6843 points on the one below.
    n = 1024
    ref0, sec0 = split_pair(n)
    allvalid = trues(n, n)
    fref, = AutoRIFT.preprocess(ref0, allvalid, Highpass(5))
    fsec, = AutoRIFT.preprocess(sec0, allvalid, Highpass(5))

    # A no-data border and an interior hole, the shape reprojection onto a common grid leaves behind.
    # Float only: an integer image cannot carry a non-finite value at all, which is why the
    # substitution is a no-op by dispatch for one.
    function nodata!(A)
        A[1:24, :] .= NaN32
        A[:, 1:24] .= NaN32
        A[400:440, 400:440] .= NaN32
        return A
    end

    # High-pass output is mean-removed, so it straddles zero: an unsigned type needs an offset, and one
    # gain serves both images. Clamping the filter output into `0:255` without either zeroes half the
    # texture and leaves nothing to correlate.
    gain = 100 / maximum(abs, fref)
    arms = ("Float32" => (Float32.(fref), Float32.(fsec)),
            "Float32 with no-data" => (nodata!(Float32.(fref)), nodata!(Float32.(fsec))),
            "UInt8" => (round.(UInt8, clamp.(fref .* gain .+ 128, 0, 255)),
                        round.(UInt8, clamp.(fsec .* gain .+ 128, 0, 255))),
            "Int16" => (round.(Int16, clamp.(fref .* 64, typemin(Int16), typemax(Int16))),
                        round.(Int16, clamp.(fsec .* 64, typemin(Int16), typemax(Int16)))))

    p = params(; chip_size = 32, chip_size_max = 64, grid_spacing = 16, search_radius = 12,
               preprocess = :none)
    for (tag, (a, b)) in arms
        # `correlate_tiled` takes the raw pair and prepares each block from its own window;
        # `correlate_multichip` takes the prepared scene. That asymmetry is the feature being tested.
        raw = ImagePair(a, b)
        pair = AutoRIFT._prepare(raw, p)
        grid = AutoRIFT._build_grid(size(raw), p)
        AutoRIFT._warm_grid_plans(grid, p)
        untiled = AutoRIFT.correlate_multichip(pair, grid, p)
        # The floor that stops an all-`NaN` pair from satisfying every field comparison below.
        @test count(isfinite, untiled.dx) > 1000
        # 512 puts a block boundary on the feature seam at `n / 2`, which is where an under-computed
        # halo fails; 272 does not divide the grid evenly.
        for bs in ((512, 512), (272, 272))
            assert_same_result(untiled, AutoRIFT.correlate_tiled(raw, grid, p, bs),
                               "$tag, block $bs")
        end
    end
end

@testset "a blocked run equals an untiled one on a geogrid-shaped grid" begin
    # Every other blocked-equals-untiled test here uses a grid `gridpoints` built: axis-aligned, every
    # point searchable, every coordinate a real position. A *geogrid* is none of those, and each
    # difference is load-bearing for blocking:
    #
    #   * the searchable set is sparse, so a block's window is sized from a subset of its points while
    #     `_cell_max_radius!` gives the rest a neighbour's radius and searches them anyway;
    #   * the points outside the image footprint carry a **placeholder** coordinate rather than a
    #     position, which belongs to no block's neighbourhood.
    #
    # Neither holds on a `gridpoints` grid, which is why a blocked run lost 5% of a Sentinel-1 granule
    # through 22 green golden cases with every test here passing. `tools/golden/block_gate.jl` is the
    # same assertion against a real granule; this is the version that runs in the suite.
    n = 1536
    ref, sec = split_pair(n)
    p = params(; chip_size = 32, chip_size_max = 64, grid_spacing = 16, search_radius = 12)
    raw = ImagePair(ref, sec)
    pair = AutoRIFT._prepare(raw, p)

    base = gridpoints(size(raw), 16; chip_size = 32, search_radius = 12)
    nr, nc = size(base)

    # A footprint: searchable inside a diagonal band, placeholder outside it. Diagonal rather than
    # axis-aligned so the boundary crosses both index directions, as a rotated radar footprint on a map
    # grid does — and so the cells `_decimate_level` averages over straddle it.
    inside = [abs(i - j) < 24 for i in 1:nr, j in 1:nc]
    # The placeholder coordinate: one value shared by every point outside the footprint, which is what
    # both producers do — `1.0` from `AutoRIFT.pointset(::PairGeometry)` and `0.5` from the reference's
    # own rewritten grid. Its radius is zero, which is what marks the point skipped.
    grid = AutoRIFT.rebuild(base;
        x = [inside[i, j] ? base.x[i, j] : 1.0 for i in 1:nr, j in 1:nc],
        y = [inside[i, j] ? base.y[i, j] : 1.0 for i in 1:nr, j in 1:nc],
        radius_x = [inside[i, j] ? 12 : 0 for i in 1:nr, j in 1:nc],
        radius_y = [inside[i, j] ? 12 : 0 for i in 1:nr, j in 1:nc],
        positioned = inside)

    AutoRIFT._warm_grid_plans(grid, p)
    untiled = AutoRIFT.correlate_multichip(pair, grid, p)

    # Non-vacuity, both parts. Without the first the comparison is over an empty field; without the
    # second the placeholder population is never searched and the test passes for the wrong reason.
    @test count(isfinite, untiled.dx) > 1000
    @test count(i -> !grid.positioned[i] && isfinite(untiled.dx[i]), eachindex(untiled.dx)) > 0

    # And some block really does need more than one read window, rather than the property holding
    # because nothing exercised it.
    #
    # Asserted on a **decimated** level's point set, not on the caller's grid. The caller's grid needs one
    # window per block — its placeholder points carry a zero radius, so they are not in the span at all.
    # The spread appears only once `_cell_means` blends a straddling cell's placeholder into its mean
    # coordinate, which is what a decimated level correlates.
    layout = AutoRIFT.block_layout(grid, p, size(raw), (512, 512))
    buf = AutoRIFT.block_buffers(ImagePair(ref, sec), layout)
    bufrows, bufcols = size(buf.reference)
    @test buf.capacity == (bufrows, bufcols)
    # A run reading a filter-tile cache keeps only the filtered planes, at the same capacity.
    fbuf = AutoRIFT.block_buffers(ImagePair(ref, sec), layout; filtered_only = true)
    @test fbuf.capacity == buf.capacity
    @test size(fbuf.filtered_reference) == size(fbuf.filtered_secondary_valid) == buf.capacity
    @test isempty(fbuf.reference) && isempty(fbuf.secondary_valid) && isempty(fbuf.filter_scratch)
    cs = AutoRIFT.extent(last(AutoRIFT.chip_sizes(p)))
    decim = AutoRIFT._level_decimation(p, cs)
    @test decim > 1
    sub = AutoRIFT._decimate_level(grid, trues(size(grid)), decim, nothing)
    lpts = AutoRIFT._level_points(sub.grid, p, cs, sub.wanted)
    counts = map(AutoRIFT._coarse_block_layout(layout.blocks, sub)) do b
        windows, _ = AutoRIFT._read_windows(lpts, b, layout.halo, size(raw), bufrows, bufcols)
        # Every window fits the buffers, which is what keeps `process_block_size` a memory bound
        # however the coordinates are spread.
        for w in windows
            @test length(w.rows) <= bufrows
            @test length(w.cols) <= bufcols
        end
        length(windows)
    end
    @test maximum(counts) > 1

    for bs in ((512, 512), (272, 272))
        assert_same_result(untiled, AutoRIFT.correlate_tiled(raw, grid, p, bs),
                           "geogrid-shaped, block $bs")
    end
end

@testset "a coarse grid too small to judge falls back, and still agrees" begin
    # Below the relaxed filter's window there is no evidence to restrict the fine search with, so
    # both paths search everything. The tiled path cannot substitute a policy of its own here: it
    # has to agree with the untiled run point for point, which is what this asserts. It warns,
    # because searching every point at full radius is what the coarse pass exists to avoid.
    n = 320
    a, b = shifted_pair((n, n), (2.0, -1.0); seed = 5)
    p = params(; chip_size = 32, chip_size_max = 32, grid_spacing = 32,
               search_radius = 12, coarse_stride = 4)
    raw = ImagePair(a, b)
    pair = AutoRIFT._prepare(raw, p)
    grid = AutoRIFT._build_grid(size(raw), p)

    # The configuration this testset is about: the coarse grid really is too small.
    level = AutoRIFT._level_points(grid, p, AutoRIFT.extent(32), trues(size(grid)))
    @test isnothing(AutoRIFT._coarse_points(level, p, AutoRIFT.extent(32)))

    AutoRIFT._warm_grid_plans(grid, p)
    untiled = AutoRIFT.correlate_multichip(pair, grid, p)
    tiled = @test_logs (:warn, r"coarse grid smaller") match_mode = :any begin
        AutoRIFT.correlate_tiled(raw, grid, p, (128, 128))
    end
    assert_same_result(untiled, tiled, "coarse-grid fallback")
end

@testset "_read_block materializes a window" begin
    a = reshape(collect(1:100), 10, 10)
    b = AutoRIFT._read_block(a, 3:6, 2:5)
    @test b == a[3:6, 2:5]
    # A copy, not a view: the correlator's inner loop wants contiguous memory, and mutating the
    # block must not reach back into the caller's scene.
    @test b !== a
    b[1, 1] = -1
    @test a[3, 2] != -1
end

@testset "a threaded blocked run is deterministic and bounded" begin
    # `_run_blocked` spawns `min(nblocks, nthreads)` tasks, each holding one buffer set and claiming
    # blocks from a shared counter until they run out. Two things can break that, and both are
    # invisible in a single run:
    #
    #   * a buffer set shared between tasks rather than per task, which corrupts whichever blocks a
    #     task claims after its first — the failure a `Core.Box` produces when the set is assigned
    #     inside the spawned closure instead of in a function of its own;
    #   * dynamic claiming changing the answer, which it cannot, since each block writes a disjoint
    #     slice of the output.
    #
    # Asserted as a result rather than as an allocation strategy, and repeated, because a race shows
    # up as run-to-run variation even where one run happens to agree.
    n = 1024
    ref, sec = split_pair(n)
    p = params(; chip_size = 32, chip_size_max = 32, grid_spacing = 16, search_radius = 12,
               threaded = true)
    raw = ImagePair(ref, sec)
    grid = AutoRIFT._build_grid(size(raw), p)
    AutoRIFT._warm_grid_plans(grid, p)
    untiled = AutoRIFT.correlate_multichip(AutoRIFT._prepare(raw, p), grid, p)

    # More blocks than threads on any ordinary machine, so tasks genuinely claim repeatedly.
    for bs in ((320, 320), (128, 128))
        first_run = AutoRIFT.correlate_tiled(raw, grid, p, bs)
        assert_same_result(untiled, first_run, "threaded determinism, block $bs")
        # Repeated: a race shows up as run-to-run variation even where one run happens to agree.
        for _ in 1:2
            again = AutoRIFT.correlate_tiled(raw, grid, p, bs)
            @test isequal(again.dx, first_run.dx)
            @test isequal(again.dy, first_run.dy)
            @test isequal(again.correlation, first_run.correlation)
        end
    end

    # One block and one task: the degenerate end of `min(nblocks, nthreads)`, which must still
    # agree rather than taking a different path.
    nr, nc = size(grid)
    assert_same_result(untiled, AutoRIFT.correlate_tiled(raw, grid, p, (16nr, 16nc)),
                       "threaded, single block")
end

@testset "block size is in pixels, and snaps outward to whole grid points" begin
    # The unit is pixels because pixels are what blocking bounds: a block's output is a few KiB
    # against several MiB of imagery, and the whole scene's output grid is smaller than one block's
    # read window. Grid points would name the wrong quantity, and their meaning would depend on
    # `grid_spacing` — the trap that made `benchmark/memory.jl` measure a single block twice.
    n = 2048
    p = params(; chip_size = 32, chip_size_max = 32, grid_spacing = 32, search_radius = 12)
    grid = AutoRIFT._build_grid((n, n), p)

    for px in (256, 512, 1024)
        layout = AutoRIFT.block_layout(grid, p, (n, n), (px, px))
        # No block writes more than the requested extent.
        for b in layout.blocks
            rlo, rhi = AutoRIFT._pixel_span(grid.y, b.grid_rows, b.grid_cols)
            clo, chi = AutoRIFT._pixel_span(grid.x, b.grid_rows, b.grid_cols)
            @test rhi - rlo <= px
            @test chi - clo <= px
        end
        # Doubling the request quarters the block count, which is what makes the unit an extent
        # rather than a count of anything.
        bigger = AutoRIFT.block_layout(grid, p, (n, n), (2px, 2px))
        @test length(bigger) < length(layout)
    end

    # A request at the scene's own size is one block, and a request larger than the scene still is.
    @test length(AutoRIFT.block_layout(grid, p, (n, n), (n, n))) == 1
    @test length(AutoRIFT.block_layout(grid, p, (n, n), (4n, 4n))) == 1

    # The halo comparison is now like against like, both in pixels, and names the pixel minimum.
    @test_throws "pixels is smaller than the" AutoRIFT.block_layout(grid, p, (n, n), (8, 8))

    # A caller-supplied grid need not be uniformly spaced, so the conversion walks the coordinates
    # rather than dividing by `grid_spacing`. Here the spacing rises from 40 to 400 pixels along the
    # axis, and no single `grid_spacing` describes it.
    xs = Float64[100, 140, 180, 220, 400, 600, 900, 1300]
    uneven = gridpoints(xs, xs; chip_size = 32, search_radius = 12)
    ulayout = AutoRIFT.block_layout(uneven, p, (2000, 2000), (512, 512))
    for b in ulayout.blocks
        clo, chi = AutoRIFT._pixel_span(uneven.x, b.grid_rows, b.grid_cols)
        @test chi - clo <= 512
    end
    # And it packs by extent rather than shrinking every block to fit the widest gap: the closely
    # spaced points share a block instead of each taking one.
    @test maximum(length(b.grid_cols) for b in ulayout.blocks) > 1
end

@testset "a rotated grid blocks, rather than collapsing to one block" begin
    # A gridded `PointSet` need not have separable coordinates. A radar footprint sampled onto a map
    # grid is rotated within its bounding box, so `x` and `y` both change along either index
    # direction and neither one row nor one column describes an axis. Blocking read exactly one row
    # and one column, so such a grid returned a single block at every requested size — an untiled
    # run wearing a block size, with none of the memory bound the caller asked for.
    #
    # Built here rather than read from a granule: the property is geometric, and a synthetic rotation
    # exercises it without a 6-gigapixel fixture. 45 degrees is the worst case, since it splits each
    # coordinate's motion evenly between the two index directions.
    n = 4096
    p = params(; chip_size = 32, chip_size_max = 32, grid_spacing = 32, search_radius = 12)
    step, c, s = 32.0, cospi(1 / 4), sinpi(1 / 4)
    ng = 80
    ctr = n / 2
    xs = [ctr + step * (c * (i - ng / 2) - s * (j - ng / 2)) for i in 1:ng, j in 1:ng]
    ys = [ctr + step * (s * (i - ng / 2) + c * (j - ng / 2)) for i in 1:ng, j in 1:ng]
    rot = AutoRIFT.PointSet(xs, ys, fill(12, ng, ng), fill(12, ng, ng),
                            zeros(ng, ng), zeros(ng, ng),
                            fill(32, ng, ng), fill(32, ng, ng))

    # Neither axis is separable: both coordinates move by a full block's worth along both indices.
    @test maximum(rot.x[:, 1]) - minimum(rot.x[:, 1]) > 1000
    @test maximum(rot.y[1, :]) - minimum(rot.y[1, :]) > 1000

    # It divides, and a smaller request divides it further — the property that was absent.
    coarse = AutoRIFT.block_layout(rot, p, (n, n), (2048, 2048))
    fine = AutoRIFT.block_layout(rot, p, (n, n), (1024, 1024))
    @test length(fine) > length(coarse) > 1

    # The requested size is a *bound*, and on a rotated grid it binds through both index directions at
    # once: a block of `a` rows by `b` columns spans `a·∂x/∂i + b·∂x/∂j` pixels of `x`. Sizing each axis
    # from its own budget alone overshoots — 37% on the NISAR L1 grid at an 8192-pixel request.
    for (layout, want) in ((coarse, 2048), (fine, 1024)), b in layout.blocks
        # The span the layout actually sized the window from: the searchable points grown by the reach
        # of the coarse pass's radius widening, which on this grid is every point.
        wide = AutoRIFT._widened_searchable(rot, AutoRIFT._widening_reach(p))
        rlo, rhi, clo, chi = AutoRIFT._coordinate_span(rot, b.grid_rows, b.grid_cols, wide, true)
        isnothing(rlo) && continue
        @test rhi - rlo <= want
        @test chi - clo <= want
    end

    for layout in (coarse, fine), b in layout.blocks
        # Every point still belongs to exactly one block, which the partition test below rechecks
        # globally; here it is the read window that matters.
        @test !isempty(b.grid_rows) && !isempty(b.grid_cols)
        # A block reads its own neighbourhood, never the whole scene. Before the fix a block
        # straddling the footprint edge spanned from a fill coordinate to a real one.
        @test length(b.read_rows) < n
        @test length(b.read_cols) < n
    end

    # Every grid point is written exactly once, rotation or not.
    seen = falses(ng, ng)
    for b in fine.blocks
        seen[b.grid_rows, b.grid_cols] .= true
    end
    @test all(seen)

    # A block whose points are all unsearchable reads nothing at all, rather than spanning its fill
    # coordinates — which on a real geogrid is the whole scene.
    empty_radius = AutoRIFT.PointSet(xs, ys, zeros(Int, ng, ng), zeros(Int, ng, ng),
                                     zeros(ng, ng), zeros(ng, ng),
                                     fill(32, ng, ng), fill(32, ng, ng))
    for b in AutoRIFT.block_layout(empty_radius, p, (n, n), (1024, 1024)).blocks
        @test isempty(b.read_rows)
        @test isempty(b.read_cols)
    end
end

@testset "FilterTileCache matches a whole-image filter, on a miss and a hit" begin
    # A hole large enough that erosion actually removes points, not just a scattering of pixels a
    # width-5 filter's margin would absorb — the case that exercises `_filtered!`'s mask bookkeeping
    # rather than only `highpass!`'s values.
    rng = MersenneTwister(3)
    img = rand(rng, Float32, 300, 260)
    img[50:58, 60:68] .= NaN32
    mask = isfinite.(img)
    ref, sec = copy(img), img .+ 0.1f0
    sec[mask] .+= 0.05f0 .* rand(rng, Float32, count(mask))
    pair = ImagePair(ref, sec; reference_valid = mask, secondary_valid = mask)
    m = Highpass(5)
    w = AutoRIFT.filter_width(m)

    # Ground truth: the same two calls `_prepare_block`'s `Highpass` branch makes, over the whole
    # image at once rather than a block's read window.
    truth_fr = similar(img); truth_fs = similar(img)
    truth_rv = similar(mask); truth_sv = similar(mask)
    AutoRIFT.highpass!(truth_fr, pair.reference, pair.reference_valid, w)
    AutoRIFT.highpass!(truth_fs, pair.secondary, pair.secondary_valid, w)
    AutoRIFT._filtered!(truth_fr, truth_rv, pair.reference_valid, w)
    AutoRIFT._filtered!(truth_fs, truth_sv, pair.secondary_valid, w)

    c = AutoRIFT.FilterTileCache(size(img), w; tile = 64)
    rows, cols = 30:200, 40:220
    fr = Matrix{Float32}(undef, length(rows), length(cols))
    fs = similar(fr)
    rv = Matrix{Bool}(undef, size(fr))
    sv = similar(rv)

    AutoRIFT._cached_filtered_window!(fr, rv, fs, sv, c, pair, m, rows, cols)
    @test isequal(fr, truth_fr[rows, cols])
    @test isequal(fs, truth_fs[rows, cols])
    @test rv == truth_rv[rows, cols]
    @test sv == truth_sv[rows, cols]
    @test c.filled[] > 0
    @test c.served[] == 0

    # The same window again: every tile it touches is now a hit, and the answer must not move.
    fr2 = similar(fr); fs2 = similar(fs); rv2 = similar(rv); sv2 = similar(sv)
    AutoRIFT._cached_filtered_window!(fr2, rv2, fs2, sv2, c, pair, m, rows, cols)
    @test isequal(fr2, fr)
    @test isequal(fs2, fs)
    @test rv2 == rv
    @test sv2 == sv
    filled_after_first = c.filled[]
    @test c.filled[] == filled_after_first
    @test c.served[] > 0

    # A window offset by less than a tile: some of its tiles are hits (shared with the first window),
    # some are misses (never touched before) — the case a single hit-only or miss-only call cannot
    # catch.
    rows2, cols2 = 90:260, 100:260
    fr3 = Matrix{Float32}(undef, length(rows2), length(cols2))
    fs3 = similar(fr3)
    rv3 = Matrix{Bool}(undef, size(fr3))
    sv3 = similar(rv3)
    AutoRIFT._cached_filtered_window!(fr3, rv3, fs3, sv3, c, pair, m, rows2, cols2)
    @test isequal(fr3, truth_fr[rows2, cols2])
    @test isequal(fs3, truth_fs[rows2, cols2])
    @test rv3 == truth_rv[rows2, cols2]
    @test sv3 == truth_sv[rows2, cols2]
    @test c.filled[] > filled_after_first

    close(c)
    @test !isfile(c.path)
end

@testset "a filter-tile-cached blocked run equals an untiled one" begin
    # The same gate `correlate_tiled` is held to without a filter cache, now with one — caching the
    # filtered result must not change it, only how many times it is computed.
    n = 1536
    ref, sec = split_pair(n)
    p = params(; chip_size = 32, chip_size_max = 64, grid_spacing = 16, search_radius = 12)
    raw = ImagePair(ref, sec)
    pair = AutoRIFT._prepare(raw, p)
    grid = AutoRIFT._build_grid(size(raw), p)
    AutoRIFT._warm_grid_plans(grid, p)
    untiled = AutoRIFT.correlate_multichip(pair, grid, p)

    # `128` is smaller than every block below, forcing several tiles per block and, since the coarse
    # and fine passes of two chip-size levels all read the same tiles, real reuse rather than only a
    # miss per block. `512` is larger than the smaller block, so some blocks fit inside one tile.
    for bs in ((320, 320), (208, 704)), tile in (128, 512)
        assert_same_result(untiled, AutoRIFT.correlate_tiled(raw, grid, p, bs, tile),
                           "block $bs, filter tile $tile")
    end
end

@testset "a $(nameof(typeof(m)))-filtered run is cached and pooled like a high-passed one" for m in
        (Wallis(5, 0.0), WallisHighpass(5, 0.0))
    @test AutoRIFT._poolable(m)

    # A cached tile against the whole-image filter: values and eroded mask, on a miss and a hit,
    # over an image with a hole the erosion has to reach.
    rng = MersenneTwister(4)
    img = 100 .+ 20 .* rand(rng, Float32, 300, 260)
    img[50:58, 60:68] .= NaN32
    mask = isfinite.(img)
    pair = ImagePair(img, img .+ 0.5f0; reference_valid = mask, secondary_valid = mask)
    w = AutoRIFT.filter_width(m)
    truth_f, truth_v = AutoRIFT.preprocess(pair.reference, pair.reference_valid, m)
    c = AutoRIFT.FilterTileCache(size(img), w; tile = 64)
    rows, cols = 30:200, 40:220
    fr = Matrix{Float32}(undef, length(rows), length(cols)); fs = similar(fr)
    rv = Matrix{Bool}(undef, size(fr)); sv = similar(rv)
    for _ in 1:2
        AutoRIFT._cached_filtered_window!(fr, rv, fs, sv, c, pair, m, rows, cols)
        @test isequal(fr, truth_f[rows, cols])
        @test rv == truth_v[rows, cols]
    end
    @test c.served[] > 0
    close(c)

    # A whole cached, blocked run equals the untiled one.
    ref, sec = split_pair(1536)
    p = params(; chip_size = 32, chip_size_max = 64, grid_spacing = 16, search_radius = 12, preprocess = m)
    raw = ImagePair(ref, sec)
    grid = AutoRIFT._build_grid(size(raw), p)
    AutoRIFT._warm_grid_plans(grid, p)
    untiled = AutoRIFT.correlate_multichip(AutoRIFT._prepare(raw, p), grid, p)
    for tile in (nothing, 128)
        assert_same_result(untiled, AutoRIFT.correlate_tiled(raw, grid, p, (320, 320), tile),
                           "$(nameof(typeof(m))), filter tile $tile")
    end
end
