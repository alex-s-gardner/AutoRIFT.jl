# Pre-correlation filtering.
#
# Layer 2: depends on nothing else in the package.
#
# Two acquisitions of the same scene differ radiometrically as well as geometrically —
# different sun angle, different atmosphere, different sensor gain. Correlation should
# respond to *texture*, not to that difference, so the low-frequency content is removed
# first. This is not a refinement: without it the correlation surface is dominated by
# the brightness mismatch and the peak is unreliable.
#
# ---------------------------------------------------------------------------
# Where these run in the pipeline
# ---------------------------------------------------------------------------
#
# In the production driver, only the high-pass filter runs inside the correlator. The
# Wallis and destriping filters are applied *outside* — before reprojection and before
# the grid is built — because they need the imagery in its native projection, where
# the sensor's own artefacts (Landsat-7 scan-line gaps, Landsat-4/5 striping) are
# axis-aligned. Resampling first would smear them into something no filter can remove.
#
# So the production order is **filter → reproject → build grid → correlate**, and these
# functions have to be callable standalone, ahead of everything else, as well as from
# inside `autorift`. That is why they take and return plain arrays with an explicit
# validity mask rather than reading and writing fields of a state object.

"""
    AutoRIFT.FiniteMask(parent)

The validity mask "every finite pixel of `parent`", computed on read rather than stored.

This is the default mask when a caller supplies none. It is lazy so that a blocked run forms no
scene-sized array: reading a window of the mask reads only that window of `parent`.

Materialize with [`AutoRIFT.resident`](@ref) before reducing over the whole mask or reading it more
than once.

`IndexStyle` is forwarded from `parent`.
"""
struct FiniteMask{T,A<:AbstractMatrix{T}} <: AbstractMatrix{Bool}
    parent::A
end

Base.size(m::FiniteMask) = size(m.parent)
Base.axes(m::FiniteMask) = axes(m.parent)
Base.IndexStyle(::Type{FiniteMask{T,A}}) where {T,A} = IndexStyle(A)
Base.@propagate_inbounds Base.getindex(m::FiniteMask, i::Int) = isfinite(m.parent[i])
Base.@propagate_inbounds Base.getindex(m::FiniteMask, I::Int...) = isfinite(m.parent[I...])

# A windowed read as **one** read of `parent`, then `isfinite` over the result.
#
# Without this, `mask[rows, cols]` reaches `Base`'s generic `getindex`, which fills the destination by
# calling the scalar method above once per element. For an in-memory parent that is merely a slow loop.
# For a disk-backed one it is a separate read per pixel, and the cost is not subtle: measured on a
# lazy GeoTIFF window of 369x369, 1.5 ms to read the imagery against 37.3 s through the mask — 25,000x,
# or 274 us per element. `_read_block!` reads a mask window per block, so a blocked run over a lazy
# raster spent essentially all of its time here.
#
# Indexed with ranges only, which is what a block read uses. A scalar index still takes the methods
# above, and anything more exotic falls back to `Base` — correct, just not accelerated.
Base.@propagate_inbounds function Base.getindex(m::FiniteMask, rows::AbstractUnitRange,
                                                cols::AbstractUnitRange)
    return map(isfinite, m.parent[rows, cols])
end

# Whether `m` is the finiteness of exactly `img`, so that a read of `m` follows from a read of `img`
# and costs nothing further: `_read_mask_block!` computes it from the window already in the buffer,
# `_prefetch_mask` rebuilds it over the prefetched array, and `_mask_bytes` charges nothing for it.
#
# One predicate rather than the test at each of those, so what the estimate charges and what the read
# costs cannot diverge. Identity, not equality: two masks over equal arrays are still two reads.
_derived_from(::AbstractMatrix{Bool}, ::AbstractMatrix) = false
_derived_from(m::FiniteMask, img::AbstractMatrix) = m.parent === img

"""
    AutoRIFT.resident(mask) -> AbstractMatrix{Bool}

`mask` backed by storage: itself if it already is, one pass over it if it is computed.

Call this before any whole-array reduction over a mask, and before reading one repeatedly. The
windowed filters do both.

Only the lazy masks this package constructs are recognized. A caller supplying a computed
`AbstractMatrix{Bool}` of their own should materialize it first or add a method here.
"""
resident(m::AbstractMatrix{Bool}) = m
# `map` over the parent, not `Matrix{Bool}(m)`. The conversion indexes `m` element by element, which
# for a disk-backed parent is one read per pixel: the same defect `FiniteMask`'s windowed `getindex`
# had, on the whole-array path this time. `map` reads the parent once. Same result, same allocation.
resident(m::FiniteMask) = map(isfinite, m.parent)

# The windowed filters read their mask many times over and begin with a whole-array `all`, so a
# computed mask is the wrong representation for them: `all` on a `FiniteMask` costs 425 us at 1024²
# against 4.6 for a dense one, and the per-window reads then repeat that work.
#
# Materializing here rather than trusting every caller to is what makes the invariant structural.
# `_prepare` already calls `resident`, so these methods are unreachable from the untiled path, and
# `_read_block!` copies into dense buffers, so they are unreachable from the blocked one. They exist
# for the third caller — a future one — that would otherwise be correct but quietly slow.
_masked_boxmean!(out::AbstractMatrix{Float32}, img::AbstractMatrix, mask::FiniteMask, w::Int,
                 scratch::Union{Nothing,AbstractMatrix{<:AbstractFloat}}) =
    _masked_boxmean!(out, img, resident(mask), w, scratch)

_erode_mask!(out::AbstractMatrix{Bool}, mask::FiniteMask, w::Int) =
    _erode_mask!(out, resident(mask), w)

"""
    ImagePair{T}

The two images to correlate, with their validity masks.

`reference` is the earlier acquisition and `secondary` the later one.

`reference_valid` and `secondary_valid` mark pixels carrying real data. Invalid pixels arise from
sensor gaps, cloud masks, and the no-data border left by reprojection. They do not contribute to a
correlation.

The two images and the two masks have separate type parameters, so a pair may mix containers: a lazy
reference with a resident secondary, or a default [`AutoRIFT.FiniteMask`](@ref) beside a supplied
dense mask.

The constructor throws `DimensionMismatch` unless both images and both masks have the same size.
"""
struct ImagePair{T<:ImageElement,A<:AbstractMatrix{T},B<:AbstractMatrix{T},
                 Mr<:AbstractMatrix{Bool},Ms<:AbstractMatrix{Bool}}
    reference::A
    secondary::B
    reference_valid::Mr
    secondary_valid::Ms

    function ImagePair(reference::A, secondary::B, reference_valid::Mr,
                       secondary_valid::Ms) where {T<:ImageElement,A<:AbstractMatrix{T},
                                                   B<:AbstractMatrix{T},
                                                   Mr<:AbstractMatrix{Bool},
                                                   Ms<:AbstractMatrix{Bool}}
        size(reference) == size(secondary) || throw(DimensionMismatch(
            "reference is $(size(reference)) but secondary is $(size(secondary)); " *
            "the two images must be co-registered to a common grid before " *
            "correlation"))
        size(reference_valid) == size(reference) || throw(DimensionMismatch(
            "reference_valid is $(size(reference_valid)) but reference is " *
            "$(size(reference))"))
        size(secondary_valid) == size(secondary) || throw(DimensionMismatch(
            "secondary_valid is $(size(secondary_valid)) but secondary is " *
            "$(size(secondary))"))
        return new{T,A,B,Mr,Ms}(reference, secondary, reference_valid, secondary_valid)
    end
end

"""
    ImagePair(reference, secondary; reference_valid = nothing, secondary_valid = nothing)

Build an [`ImagePair`](@ref), deriving validity masks from finiteness when not given.

A pixel is invalid if it is not finite. Zero is a valid value; pass an explicit mask when the
sensor uses a fill value.

The derived mask is an [`AutoRIFT.FiniteMask`](@ref), which computes `isfinite` on read. The
constructor therefore does not read the imagery and forms no scene-sized array, which a run with
`process_block_size` requires.
"""
function ImagePair(reference::AbstractMatrix, secondary::AbstractMatrix;
                   reference_valid = nothing, secondary_valid = nothing)
    rv = isnothing(reference_valid) ? FiniteMask(reference) : validmask(reference_valid)
    sv = isnothing(secondary_valid) ? FiniteMask(secondary) : validmask(secondary_valid)
    return ImagePair(reference, secondary, rv, sv)
end

# A supplied mask, as an `AbstractMatrix{Bool}` and without copying.
#
# Passed through as given rather than converted to `Matrix{Bool}`: a lazy `Raster` mask converted
# here would be materialized at construction, which is the scene-sized allocation blocking exists to
# avoid. `resident` is where materialization happens instead, at the one consumer that needs it.
#
# Not copying is also what lets a `Cache` decide by identity whether an image it holds is already
# prepared — a defensive copy would silently turn every reuse into a re-filter.
validmask(m::AbstractMatrix{Bool}) = m
validmask(m::AbstractMatrix) = Matrix{Bool}(m)

Base.size(p::ImagePair) = size(p.reference)
Base.eltype(::ImagePair{T}) where {T} = T

"""
    valid(pair::ImagePair) -> AbstractMatrix{Bool}

Pixels valid in both images: the intersection of the two validity masks. It also determines which
grid points are searched.
"""
valid(p::ImagePair) = _and_masks(p.reference_valid, p.secondary_valid)

# Two validity masks intersected, as the `BitMatrix` broadcasting would have produced.
#
# A `BitArray` packs 64 elements into each `UInt64`, so a range of *elements* cannot be handed to a
# task: two tasks writing distinct elements of one word read-modify-write the same memory and lose
# each other's bits. The split is therefore over the result's `chunks`, where each task owns whole
# `UInt64`s of a plain `Vector` and nothing is shared.
#
# Each slice broadcasts over its own elements and copies the words that come back, rather than
# packing them a bit at a time: `Base` packs through a cache of 1024 `Bool`s and beats a hand-written
# `|=` loop by 2x even before threading. The slice starts on a word boundary, so its words land in
# `out` unshifted and the final one keeps the zero tail a `BitArray` requires.
#
# A whole scene is one element per pixel, and the mask is read twice per element, so this is
# bandwidth-bound rather than compute-bound — it scales well short of the thread count.
function _and_masks(a::AbstractMatrix{Bool}, b::AbstractMatrix{Bool})
    axes(a) == axes(b) ||
        throw(DimensionMismatch("validity masks must match: $(axes(a)) vs $(axes(b))"))
    Base.require_one_based_indexing(a, b)
    out = BitMatrix(undef, size(a))
    chunks = out.chunks
    n = length(a)
    _parallel_slices(eachindex(chunks), n) do words
        lo = (first(words) - 1) * 64 + 1
        hi = min(last(words) * 64, n)
        slice = @views a[lo:hi] .& b[lo:hi]
        copyto!(chunks, first(words), slice.chunks, 1, length(slice.chunks))
    end
    return out
end

# Both masks already packed: the intersection is one `&` per 64 pixels, on words that line up with
# the result's. The cost is the word count, not the pixel count.
function _and_masks(a::BitMatrix, b::BitMatrix)
    axes(a) == axes(b) ||
        throw(DimensionMismatch("validity masks must match: $(axes(a)) vs $(axes(b))"))
    out = BitMatrix(undef, size(a))
    oc, ac, bc = out.chunks, a.chunks, b.chunks
    _parallel_slices(eachindex(oc), length(oc)) do words
        @views oc[words] .= ac[words] .& bc[words]
    end
    return out
end

# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------

"""
    preprocess(pair::ImagePair, method) -> ImagePair

Apply a pre-correlation filter to both images, returning a new pair with an updated
validity mask.

`method` is a [`PreprocessMethod`](@ref) or the `Symbol` naming one. The result is
`Float32` regardless of input type, since every filter produces signed values.

The validity mask can only shrink: a filter with a `w`-wide window spreads each invalid pixel over a
`w`-wide neighborhood, because an output computed partly from fill values is not a measurement.
"""
preprocess(pair::ImagePair, method::Symbol) = preprocess(pair, _preprocess(method, nokw))

# One image at a time is the primitive, and the pair is two calls. Every filter here is
# per-image — nothing about filtering the reference depends on the secondary — and saying so
# is what lets a `Cache` re-filter only the image that changed when a time series advances.
preprocess(pair::ImagePair, m::PreprocessMethod) = ImagePair(
    preprocess(pair.reference, pair.reference_valid, m),
    preprocess(pair.secondary, pair.secondary_valid, m))

# No filter means no conversion: the image passes through with its own element type, so `Int16`
# imagery stays 2 bytes per pixel rather than becoming 4. The correlator handles any `T<:Real`,
# and this stage is memory-bandwidth-bound, so widening for no numerical gain would be the
# expensive kind of harmless. A copy is still made, because the caller's array must not be
# aliased by a pipeline that may write to it.
"""
    preprocess(img, mask, method) -> (filtered, mask)

Filter a single image, returning it with its shrunken validity mask.

The pair form applies this to each image. Filtering per image lets a time series filter each
acquisition once, although it is the secondary of one pair and the reference of the next.
"""
preprocess(img::AbstractMatrix, mask::AbstractMatrix{Bool}, ::NoPreprocess) =
    (copy(img), copy(mask))

# `{<:Real}` rather than a bare `AbstractMatrix`: these are amplitude filters, and saying so in the
# signature is what makes the complex rejection below unambiguous rather than a tie the compiler
# has to be told how to break. Aqua's ambiguity check catches the alternative.
preprocess(img::AbstractMatrix{<:Real}, mask::AbstractMatrix{Bool}, m::Highpass) =
    _filtered(highpass(img, mask, m.width), mask, m.width)

preprocess(img::AbstractMatrix{<:Real}, mask::AbstractMatrix{Bool}, m::Wallis) =
    _filtered(wallis(img, mask, m.width, m.min_std), mask, m.width)

preprocess(img::AbstractMatrix{<:Real}, mask::AbstractMatrix{Bool}, m::WallisHighpass) =
    _filtered(wallis_highpass(img, mask, m.width, m.min_std), mask, m.width)

preprocess(img::AbstractMatrix{<:Real}, mask::AbstractMatrix{Bool}, m::WallisGapfill) =
    preprocess(img, mask, m, UInt64(0))

"""
    preprocess(img, mask, method, seed::UInt64) -> (filtered, mask)

[`preprocess`](@ref) with the seed for the one filter that draws random numbers.

Only [`WallisGapfill`](@ref) reads `seed`, which seeds a fresh `Random.Xoshiro` for each call. Every
other method ignores it.
"""
preprocess(img::AbstractMatrix, mask::AbstractMatrix{Bool}, m::PreprocessMethod, ::UInt64) =
    preprocess(img, mask, m)

# A fresh `Xoshiro(seed)` per call rather than the global stream: the two images of a pair, and two
# runs of the same pair, must fill identically, and a shared generator makes the fill depend on call
# order. The reference draws from NumPy's unseeded global generator and so is not reproducible
# against itself.
preprocess(img::AbstractMatrix{<:Real}, mask::AbstractMatrix{Bool}, m::WallisGapfill,
           seed::UInt64) =
    wallis_gapfill(img, mask, m.width, m.min_std; rng = Random.Xoshiro(seed))

# Pointwise, so no window and no mask erosion: `_filtered` is not used and the mask passes
# through with only the pixels the log could not represent removed.
preprocess(img::AbstractMatrix{<:Real}, mask::AbstractMatrix{Bool}, ::Decibel) =
    decibel(img, mask)

preprocess(img::AbstractMatrix{<:Real}, mask::AbstractMatrix{Bool}, m::Sobel) =
    _filtered(sobel(img, mask, m.width), mask, m.width)

preprocess(img::AbstractMatrix{<:Real}, mask::AbstractMatrix{Bool}, m::Laplacian) =
    _filtered(laplacian(img, mask, m.width), mask, m.width)

# ---------------------------------------------------------------------------
# Wallis with gap filling
# ---------------------------------------------------------------------------

"""
    wallis_gapfill(img, mask, width, std_cutoff; rng) -> (Matrix{Float32}, Matrix{Bool})

[`wallis`](@ref), with interior no-data gaps and low-contrast patches replaced by white noise.

For Landsat-7 imagery acquired after the 2003 Scan Line Corrector failure, which has wedge-shaped
interior gaps. Masking a gap invalidates every chip that overlaps it. Filling it with noise instead
suppresses the correlation peak where a chip is mostly gap, and keeps chips that only touch one.

The noise is standard normal and not rescaled: [`wallis`](@ref) has already divided by the local
standard deviation, so valid pixels have about unit variance.

Each pixel falls in one of three regions:

  * **Measured**: enough valid neighbors and enough contrast. Normalized as in [`wallis`](@ref).
  * **Filled**: an interior gap, or a patch whose local standard deviation is below `std_cutoff`,
    within 30 pixels of valid data. Replaced by noise and marked valid.
  * **Excluded**: more than 30 pixels from any valid pixel. Set to zero and marked invalid.

`std_cutoff` is an absolute threshold on the local standard deviation, in the input's units. A
low-contrast window is filled, whereas [`Wallis`](@ref)'s `min_std` clamps the divisor.

Gaps are taken from `mask`, not from `img == 0`. A sensor that writes zeros as fill needs a mask
that says so.

`rng` supplies the noise. Throws `DimensionMismatch` if `img` and `mask` differ in axes.
"""
function wallis_gapfill(img::AbstractMatrix{<:Real}, mask::AbstractMatrix{Bool},
                        width::Integer, std_cutoff::Real;
                        rng::Random.AbstractRNG = Random.default_rng())
    axes(img) == axes(mask) || throw(DimensionMismatch(
        "image and mask must share axes: $(axes(img)) vs $(axes(mask))"))
    Base.require_one_based_indexing(img, mask)
    w = Int(width)

    buff = _gapfill_buffer(w)

    # An interior gap is an invalid pixel with real data within `GAPFILL_REACH`. The outer
    # border of a scene fails that test, which is what keeps a whole invalid margin from being
    # filled with noise that has nothing to be consistent with.
    near_data = dilate_within(mask, GAPFILL_REACH)
    gaps = dilate_within(near_data .& .!mask, buff)

    # Where the output means anything at all: real data, plus the grown interior gaps.
    domain = mask .| gaps

    mean = _masked_boxmean(img, mask, w)
    sd = _masked_boxstd(img, mask, mean, w)

    # `!(sd >= cutoff)` rather than `sd < cutoff` so a `NaN` standard deviation — a window with
    # no valid neighbour — counts as low contrast rather than as passing the test.
    cutoff = Float32(std_cutoff)
    flat = similar(mask, Bool)
    @inbounds for i in eachindex(flat, sd)
        flat[i] = !(sd[i] >= cutoff)
    end

    # Fill the gaps and the flat patches, but only inside the domain.
    fill = (gaps .| dilate_within(flat, buff)) .& domain

    out = Matrix{Float32}(undef, size(img))
    v = Matrix{Bool}(undef, size(mask))
    @inbounds for i in eachindex(out, img, mask)
        if !domain[i]
            out[i] = 0.0f0
            v[i] = false
        elseif fill[i]
            # Unit-variance noise, matching what the normalization leaves behind elsewhere.
            out[i] = Float32(randn(rng))
            v[i] = true
        else
            # `mask[i]` holds here without testing it: this branch needs `domain[i] && !fill[i]`,
            # and `gaps ⊆ fill ⊆ domain`, so `!fill` implies `!gaps`, and `(mask | gaps) && !gaps`
            # is `mask`. A non-finite local statistic is still possible, though, and lands below.
            m, s = mean[i], sd[i]
            if isfinite(m) && isfinite(s) && s > 0
                out[i] = (Float32(img[i]) - m) / s
                v[i] = true
            else
                out[i] = 0.0f0
                v[i] = false
            end
        end
    end
    return out, v
end

# ---------------------------------------------------------------------------
# Amplitude-in-decibels, and the derivative filters built on it
# ---------------------------------------------------------------------------

"""
    decibel(img, mask) -> (Matrix{Float32}, Matrix{Bool})

Amplitude to decibels, `20 log10(A)`, with the mask narrowed to the pixels that have one.

The input is amplitude, so the factor is 20 rather than 10. Intended for radar, where brightness
varies multiplicatively and the log turns that into an additive offset the windowed filters remove.

A pixel whose amplitude is not positive, or that is masked, has no decibel value. It is written as
zero and marked invalid in the returned mask.
"""
function decibel(img::AbstractMatrix{<:Real}, mask::AbstractMatrix{Bool})
    axes(img) == axes(mask) || throw(DimensionMismatch(
        "image and mask must share axes: $(axes(img)) vs $(axes(mask))"))
    out = Matrix{Float32}(undef, size(img))
    v = Matrix{Bool}(undef, size(mask))
    @inbounds for i in eachindex(out, img, mask)
        a = Float32(img[i])
        # `a > 0` excludes the fill value the reference conflates with darkness, and also
        # excludes a negative sample, which amplitude data should not contain at all.
        if mask[i] && a > 0
            out[i] = 20.0f0 * log10(a)
            v[i] = true
        else
            out[i] = 0.0f0
            v[i] = false
        end
    end
    return out, v
end

"""
    bytescale(img, mask) -> Matrix{UInt8}

Rescale `img` to 256 levels by its own mean and standard deviation: `±3σ` about the mean maps onto
`0:255`, and a masked or non-finite pixel becomes zero.

Reproduces the last step the ITS_LIVE production driver applies before correlating
(`autoRIFT.py:345-379`). Three details of the reference's arithmetic change the result:

  * The statistics are the sample standard deviation (`n - 1` in the denominator).
  * The multiplier is 256, not 255, so the top of the `±3σ` window lands one level past the
    representable range and is clipped.
  * Values are clipped before rounding, so a value above the window becomes `255`.

`mask` selects the pixels the mean and standard deviation are taken over. Every pixel outside it, and
every non-finite pixel, is written as zero.

Per-pixel arithmetic runs in the image's own precision, `T = float(eltype(img))`. The two sums
accumulate in `Float64`: a `Float32` accumulator over a scene-sized array loses the addends. On the
10980² highpass field of the golden Sentinel-2 pair it gives a standard deviation of 278.97 against
296.55 in `Float64`, which rescales every pixel.

A one-level difference from the reference remains where a value sits on a rounding boundary: the
pinned fixtures agree on all but 1 pixel of 49,827, and over the golden Sentinel-2 scene 99.9984% of
pixels agree exactly and the rest are within one level.

Throws `ArgumentError` if fewer than two pixels are valid or the valid pixels have zero standard
deviation. Quantizing before correlating costs accuracy (see `dev/CORRECTNESS.md`).
"""
function bytescale(img::AbstractMatrix{<:Real}, mask::AbstractMatrix{Bool})
    axes(img) == axes(mask) || throw(DimensionMismatch(
        "image and mask must share axes: $(axes(img)) vs $(axes(mask))"))
    T = float(eltype(img))
    # Each *term* is formed in `T`, as the reference forms it, and the *accumulation* runs in `Float64`.
    # `np.mean`/`np.std` sum pairwise, whose error grows with `log n` rather than `n`, so over a
    # scene-sized array they return essentially the exact value — a naive `T` accumulator does not model
    # them, it collapses. On the 10980² highpass field of the golden Sentinel-2 pair the sum of squared
    # deviations reaches 1e13 while each addend is ~1e5, past what a `Float32` accumulator can register:
    # the standard deviation comes out 278.97 against a true 296.55. That 5.9% error rescales every pixel
    # of the image, not a few near a boundary.
    n = 0
    total = 0.0
    for i in eachindex(img, mask)
        (mask[i] && isfinite(img[i])) || continue
        n += 1
        total += Float64(img[i])
    end
    n > 1 || throw(ArgumentError(
        "bytescale needs at least two valid pixels to estimate a standard deviation, got $n"))
    m = T(total / n)
    sq = 0.0
    for i in eachindex(img, mask)
        (mask[i] && isfinite(img[i])) || continue
        d = T(img[i]) - m
        sq += Float64(d * d)
    end
    # `np.std` divides by `n` and the reference corrects to the sample form by `sqrt(n / (n - 1))`.
    # Written as the corrected sum directly, which is the same value.
    s = T(sqrt(sq / (n - 1)))
    s > 0 || throw(ArgumentError(
        "bytescale needs a non-zero standard deviation; all $n valid pixels are equal, so the " *
        "image carries no texture to correlate"))

    lo = m - T(3) * s
    width = T(6) * s
    out = Matrix{UInt8}(undef, size(img))
    for i in eachindex(out, img, mask)
        # `256`, and clamped before rounding — both the reference's, and both change the answer.
        v = mask[i] ? (T(img[i]) - lo) / width * T(256) : zero(T)
        out[i] = isfinite(v) ? round(UInt8, clamp(v, zero(T), T(255))) : 0x00
    end
    return out
end

"""
    sobel(img, mask, width) -> Matrix{Float32}

Sum of the x and y Sobel derivative kernels of side `width`, applied as one kernel.

The output is `Gx + Gy`, with the two derivative kernels added and convolved once. It is not the
gradient magnitude `sqrt(Gx² + Gy²)` or `|Gx| + |Gy|`, so the response is directional: it partially
cancels along one diagonal and reinforces along the other, and it is not an edge strength.

Kernels are the unnormalized separable binomial-difference pair OpenCV's `getDerivKernels`
returns, so at `width = 5` the x kernel is `[-1,-2,0,2,1] ⊗ [1,4,6,4,1]`.
"""
sobel(img::AbstractMatrix{<:Real}, mask::AbstractMatrix{Bool}, width::Integer) =
    _convolve_masked(img, mask, _summed_deriv_kernel(Int(width), 1))

"""
    laplacian(img, mask, width) -> Matrix{Float32}

Laplacian of the **decibel** image: `∂²/∂x² + ∂²/∂y²` applied to `20 log10(A)`.

The log is taken first. Radar brightness varies multiplicatively, so a second derivative of raw
amplitude scales with local brightness. In decibels that variation is an additive offset, which a
second derivative removes.

Second-order kernels of side `width` are summed across the two axes and applied as one convolution.
"""
function laplacian(img::AbstractMatrix{<:Real}, mask::AbstractMatrix{Bool}, width::Integer)
    db, dbmask = decibel(img, mask)
    return _convolve_masked(db, dbmask, _summed_deriv_kernel(Int(width), 2))
end

# The `order`-th derivative along x plus the same along y, as one `w`-by-`w` kernel.
#
# Summing the two separable outer products rather than convolving twice and adding is what the
# reference does, and it is also why one convolution suffices. For `order = 2` this is exactly
# OpenCV's `Laplacian(ksize = w)`; for `order = 1` it is the reference's `Sobel`, which is
# directional rather than a gradient magnitude — see [`sobel`](@ref).
function _summed_deriv_kernel(w::Int, order::Int)
    deriv, smooth = _deriv_kernels(w, order)
    return _outer(deriv, smooth) .+ _outer(smooth, deriv)
end

# The separable derivative kernels OpenCV's `getDerivKernels(order, 0, w, normalize=false)`
# returns: an `order`-th central difference widened by binomial smoothing, and the binomial
# smoother for the perpendicular axis.
#
# Built from Pascal's triangle rather than tabulated, and pinned against OpenCV's own output by
# `test/preprocess.jl`. Both factors are a binomial row: the smoother is row `w-1`, and the
# derivative is the three-tap difference convolved with row `w-3`. That widening is why width 5
# gives `[-1,-2,0,2,1]` rather than a bare `[-1,0,1]`.
function _deriv_kernels(w::Int, order::Int)
    (isodd(w) && w >= 3) || throw(ArgumentError(
        "derivative kernel width must be odd and at least 3, got $w"))
    order in (1, 2) || throw(ArgumentError("derivative order must be 1 or 2, got $order"))
    smooth = _binomial_row(w)
    base = order == 1 ? Float32[-1, 0, 1] : Float32[1, -2, 1]
    return _conv1(base, _binomial_row(w - 2)), smooth
end

# Row `n-1` of Pascal's triangle, as a length-`n` vector: the binomial smoother of width `n`.
_binomial_row(n::Int) = [Float32(binomial(n - 1, k)) for k in 0:(n - 1)]

# Full 1-D convolution, for composing the small kernel factors above.
function _conv1(a::AbstractVector{Float32}, b::AbstractVector{Float32})
    out = zeros(Float32, length(a) + length(b) - 1)
    for (i, ai) in pairs(a), (j, bj) in pairs(b)
        out[i + j - 1] += ai * bj
    end
    return out
end

_outer(col::Vector{Float32}, row::Vector{Float32}) = col .* transpose(row)

# Correlate `img` with `kernel`, excluding invalid pixels from every window rather than letting
# them contribute zeros.
#
# That exclusion is the difference from the reference, which zero-pads: a no-data border there
# biases every output within half a kernel of it, and the bias looks like an edge — exactly what
# a derivative filter is meant to detect. Here a window with no valid pixel is `NaN`, which
# `_filtered` then records in the mask.
#
# Renormalizing by the weight actually used would be wrong for a derivative kernel, whose
# coefficients sum to zero: there is no mean to preserve, so the valid coefficients are applied
# as they stand.
function _convolve_masked(img::AbstractMatrix{<:Real}, mask::AbstractMatrix{Bool},
                          kernel::AbstractMatrix{Float32})
    axes(img) == axes(mask) || throw(DimensionMismatch(
        "image and mask must share axes: $(axes(img)) vs $(axes(mask))"))
    # The other filters in this file return a 1-based `Matrix{Float32}`, and `_filtered` requires
    # one, so declare the assumption rather than appearing generic and producing an offset result.
    Base.require_one_based_indexing(img, mask)
    kh, kw = size(kernel)
    # Left-biased centre, matching the window conventions in `window.jl` so an even width — which
    # the constructors reject, but which a direct call could still reach — lands consistently.
    ci, cj = (kh ÷ 2) + 1, (kw ÷ 2) + 1
    nr, nc = size(img)
    out = Matrix{Float32}(undef, nr, nc)

    # The interior, where every tap of the window is in bounds, so the per-tap range test the edge
    # loop needs cannot fail. Splitting it out is worth a measurement rather than assumed: the taps
    # are cheap enough that the two range checks per tap dominated, and hoisting them out of the
    # interior — which is all but a `kh`-wide frame of the image — cut the filter by a third.
    #
    # `all(mask)` decides the mask test the same way, and for the same reason `_masked_boxmean!` and
    # `_erode_mask!` both check it: a gap-free image is the common case, and on one the test is pure
    # overhead. Both loops are otherwise identical, which is why the body is a macro-free function
    # of the mask predicate rather than two hand-copied loops.
    dense = all(mask)
    ilo, ihi = ci, nr - (kh - ci)
    jlo, jhi = cj, nc - (kw - cj)
    @inbounds for j in 1:nc, i in 1:nr
        interior = ilo <= i <= ihi && jlo <= j <= jhi
        acc = 0.0f0
        any_valid = false
        if interior && dense
            # Nothing to test: every tap is in bounds and every pixel is valid.
            for kj in 1:kw
                jj = j + (kj - cj)
                for ki in 1:kh
                    acc += kernel[ki, kj] * Float32(img[i + (ki - ci), jj])
                end
            end
            any_valid = true
        elseif interior
            for kj in 1:kw
                jj = j + (kj - cj)
                for ki in 1:kh
                    ii = i + (ki - ci)
                    mask[ii, jj] || continue
                    acc += kernel[ki, kj] * Float32(img[ii, jj])
                    any_valid = true
                end
            end
        else
            for kj in 1:kw
                jj = j + (kj - cj)
                1 <= jj <= nc || continue
                for ki in 1:kh
                    ii = i + (ki - ci)
                    1 <= ii <= nr || continue
                    mask[ii, jj] || continue
                    acc += kernel[ki, kj] * Float32(img[ii, jj])
                    any_valid = true
                end
            end
        end
        out[i, j] = any_valid ? acc : NaN32
    end
    return out
end

# ---------------------------------------------------------------------------
# Complex input
# ---------------------------------------------------------------------------

"""
    deramp(img::AbstractMatrix{<:Complex}, mask, axis = :both) -> Matrix{ComplexF32}

Remove the linear phase ramp from a complex image. See [`Deramp`](@ref).

The ramp is estimated from the image itself, following ISCE2's `cuAmpcor` (`cuDeramp.cu`, method 1).
For each axis, the conjugate products of adjacent valid pixels are summed and the argument of the
sum is the phase gradient per pixel. Summing the products weights each pair by `|z_i||z_{i+1}|`, so
bright pixels dominate, and the argument is taken once after the sum, so no phase unwrapping is
needed.

`axis` is `:x`, `:y`, or `:both`. Invalid pixels are excluded from the estimate but are still
deramped. The phase is referenced to the first sample.
"""
function deramp(img::AbstractMatrix{<:Complex}, mask::AbstractMatrix{Bool},
                axis::Symbol = :both)
    nr, nc = size(img)

    # Accumulate in ComplexF64: this is a sum over the whole image, so it is exactly the long
    # accumulation chain that `integral.jl` argues for double precision on.
    phase_y = 0.0
    if axis !== :x
        acc = zero(ComplexF64)
        @inbounds for j in 1:nc, i in 1:(nr - 1)
            # Both pixels must be real data for their phase difference to mean anything.
            (mask[i, j] && mask[i + 1, j]) || continue
            acc += conj(ComplexF64(img[i, j])) * ComplexF64(img[i + 1, j])
        end
        phase_y = atan(imag(acc), real(acc))
    end

    phase_x = 0.0
    if axis !== :y
        acc = zero(ComplexF64)
        @inbounds for j in 1:(nc - 1), i in 1:nr
            (mask[i, j] && mask[i, j + 1]) || continue
            acc += conj(ComplexF64(img[i, j])) * ComplexF64(img[i, j + 1])
        end
        phase_x = atan(imag(acc), real(acc))
    end

    # Zero-based offsets, so the ramp is removed *about the first sample* rather than about the
    # origin of a 1-based index. Either is a valid deramp — they differ by a constant phase, which
    # coherence is invariant to after the complex mean is removed — but matching cuAmpcor's
    # convention keeps the recovered coefficients directly comparable to it.
    out = Matrix{ComplexF32}(undef, nr, nc)
    @inbounds for j in 1:nc, i in 1:nr
        out[i, j] = ComplexF32(ComplexF64(img[i, j]) *
                               cis(-((i - 1) * phase_y + (j - 1) * phase_x)))
    end
    return out
end

"""
    ramp_phase(img::AbstractMatrix{<:Complex}, mask) -> (phase_x, phase_y)

The per-sample linear phase gradient [`deramp`](@ref) removes, in radians per pixel, as
`(phase_x, phase_y)`.
"""
function ramp_phase(img::AbstractMatrix{<:Complex}, mask::AbstractMatrix{Bool})
    nr, nc = size(img)
    accy = zero(ComplexF64)
    @inbounds for j in 1:nc, i in 1:(nr - 1)
        (mask[i, j] && mask[i + 1, j]) || continue
        accy += conj(ComplexF64(img[i, j])) * ComplexF64(img[i + 1, j])
    end
    accx = zero(ComplexF64)
    @inbounds for j in 1:(nc - 1), i in 1:nr
        (mask[i, j] && mask[i, j + 1]) || continue
        accx += conj(ComplexF64(img[i, j])) * ComplexF64(img[i, j + 1])
    end
    return atan(imag(accx), real(accx)), atan(imag(accy), real(accy))
end

preprocess(img::AbstractMatrix{<:Complex}, mask::AbstractMatrix{Bool}, m::Deramp) =
    (deramp(img, mask, m.axis), copy(mask))

# Deramping a real image is a no-op that would look like it did something, so it is an error
# naming the mismatch instead.
preprocess(::AbstractMatrix{<:Real}, ::AbstractMatrix{Bool}, ::Deramp) = throw(ArgumentError(
    "`Deramp` needs complex input, but the image is real. A real image has no phase ramp to " *
    "remove. Use `preprocess = :highpass` for real imagery, or pass the complex data."))

# The windowed filters are amplitude operations, and applying one to complex data is very
# unlikely to be what a caller meant: `Highpass` would subtract a local *complex* mean, mixing
# amplitude and phase structure into each other, and `Wallis` would divide by a standard
# deviation computed across that mixture. Rather than silently produce something defensible-looking
# but meaningless, say so and name the two things a caller probably wants.
#
# `Union` in one method rather than one per filter, because the message is the same and the list
# of amplitude filters is the thing being described.
function preprocess(::AbstractMatrix{<:Complex}, ::AbstractMatrix{Bool},
                    m::Union{Highpass,Wallis,WallisHighpass,WallisGapfill,Sobel,Laplacian,Decibel})
    throw(ArgumentError(
        "`$(nameof(typeof(m)))` is an amplitude filter and the image is complex. Applying it " *
        "would mix amplitude and phase structure into each other rather than filtering either. " *
        "For complex input use `preprocess = :deramp` (see `Coherence`), or take `abs` of the " *
        "images first and correlate the amplitudes."))
end

# The mask bookkeeping every windowed filter needs, written once. Doing it per filter is how
# the reference ended up inconsistent about it.
function _filtered(out::AbstractMatrix{Float32}, mask::AbstractMatrix{Bool}, width::Integer)
    v = _erode_mask(mask, Int(width))
    return _filtered_finish!(out, v)
end

"""
    _filtered!(out, v, mask, width) -> (out, v)

[`_filtered`](@ref)'s work, writing the eroded mask into `v` rather than allocating it.

For tiled processing, which reuses the mask buffer from block to block. `out` is modified in place.
"""
function _filtered!(out::AbstractMatrix{Float32}, v::AbstractMatrix{Bool},
                    mask::AbstractMatrix{Bool}, width::Integer)
    _erode_mask!(v, mask, Int(width))
    return _filtered_finish!(out, v)
end

"""
    AutoRIFT._finishes_nonfinite(method) -> Bool

Whether `method`'s own `preprocess` already zeroed every non-finite output and cleared those pixels
in the mask.

True for [`Highpass`](@ref), [`Wallis`](@ref), [`WallisHighpass`](@ref), [`Sobel`](@ref), and [`Laplacian`](@ref), which
finish with `AutoRIFT._filtered_finish!`. Running [`replace_nonfinite`](@ref) over their output
would allocate two full-size arrays and change nothing. The default is `false`, which for a
method that does not zero non-finite values adds a redundant pass rather than passing non-finite
values to the correlator.
"""
_finishes_nonfinite(::PreprocessMethod) = false
_finishes_nonfinite(::Union{Highpass,Wallis,WallisHighpass,Sobel,Laplacian}) = true

"""
    AutoRIFT._slabbable(method) -> Bool

Whether `method` may be applied to row slabs of an image in parallel, giving every pixel the value a
whole-image call would.

`false` for every method, so filtering runs serially. Slabbing (`AutoRIFT._preprocess_slabbed`)
is implemented, but on a 17121x16961 Landsat pair at 12 threads it cut filtering from 2.50 s to 0.89 s
and raised the whole run from 24.24 s to 30.81 s and peak RSS from 7395 to 9645 MiB, because each
task allocates a transient copy of its slab.

A method is slabbable only if both hold:

  * It has a bounded [`filter_reach`](@ref), so that a slab grown by that reach contains
    everything its own pixels need. A method with a global estimate has a negative reach.
  * It is deterministic per pixel. [`WallisGapfill`](@ref) draws its fill from one generator in a
    single scan, so slabbing would change the image.
"""
_slabbable(::PreprocessMethod) = false

# Shared tail: a filter can produce a non-finite value from finite input, so finiteness of the
# output is part of validity too.
function _filtered_finish!(out::AbstractMatrix{Float32}, v::AbstractMatrix{Bool})
    @inbounds for i in eachindex(out)
        # The value becomes zero to keep downstream arithmetic finite; the mask is what records
        # that it carries no information.
        if !isfinite(out[i])
            out[i] = 0.0f0
            v[i] = false
        end
    end
    return out, v
end

# `ImagePair` from two `(image, mask)` tuples, which is what the per-image path returns.
ImagePair((r, rv)::Tuple{AbstractMatrix,AbstractMatrix{Bool}},
          (s, sv)::Tuple{AbstractMatrix,AbstractMatrix{Bool}}) = ImagePair(r, s, rv, sv)

"""
    highpass(img, mask, width) -> Matrix{Float32}

Subtract a local mean of side `width`: the identity minus a box filter. It removes an illumination
gradient, and is the only filter the production driver applies inside the correlator.

Invalid pixels are excluded from the local mean rather than counted as zeros, so a no-data border
does not bias the mean of the pixels near it. Invalid and non-finite outputs are `NaN`.
"""
highpass(img::AbstractMatrix, mask::AbstractMatrix{Bool}, width::Integer) =
    highpass!(Matrix{Float32}(undef, size(img)), img, mask, width)

"""
    highpass!(out, img, mask, width; scratch = nothing) -> out

[`highpass`](@ref) writing into `out`, which must have `img`'s shape.

For tiled processing, which reuses `out` and `scratch` across blocks. `scratch` is a second array
of the same shape, used only when `mask` excludes something; passing one makes the call
allocation-free in that case too. Its element type must be `promote_type(eltype(img), Float32)`,
which is `Float32` for every real sensor type and `Float64` for a `Float64` image.
"""
function highpass!(out::AbstractMatrix{Float32}, img::AbstractMatrix,
                   mask::AbstractMatrix{Bool}, width::Integer;
                   scratch::Union{Nothing,AbstractMatrix{<:AbstractFloat}} = nothing)
    axes(out) == axes(img) == axes(mask) || throw(DimensionMismatch(
        "out, img and mask must share axes"))
    # In place over the local mean: each output reads only the mean at its own index, and the
    # mean is not wanted afterwards. Saves a full-size temporary on an image-sized array.
    _masked_boxmean!(out, img, mask, Int(width), scratch)
    @inbounds for i in eachindex(out)
        out[i] = mask[i] && isfinite(out[i]) ? Float32(img[i]) - out[i] : NaN32
    end
    return out
end

"""
    wallis(img, mask, width, min_std = 0.0) -> Matrix{Float32}

Wallis (1976) adaptive contrast filter: subtract the local mean and divide by the local
standard deviation over a `width`-wide window.

Equalizes contrast across the scene, so a shadowed slope and a sunlit one become comparable. In
textureless areas the division amplifies noise; `min_std` floors the divisor to limit that, and
`0.0` disables the floor. Invalid pixels, and pixels whose window has no contrast, are `NaN`.

!!! warning "The local variance is computed in a numerically poor form"
    The divisor is `sqrt(E[x²] - E[x]²)` clipped at zero, matching `_preprocess_filt_std`
    (`autoRIFT.py:47-56`). The difference of two nearly equal numbers cancels badly on a bright,
    low-contrast window. On a 256² scene of mean 130 and standard deviation 25 at `width = 5`, it
    differs from an exact `Float64` result by a median of 0.54 (up to 5.79), where squaring the
    deviations about the measured mean differs by a median of 1.5e-6. The clip at zero prevents a
    negative variance from becoming `NaN` in the validity mask.

    This form is kept for agreement with the production Python. The stable form changes 90% of a
    filtered scene by a median of 0.113 on a field clamped to ±3, and on `LT05_L1GS_001013` it
    changes the band-reject decision of [`Destripe`](@ref). `dev/CORRECTNESS.md` item 4 records the
    plan to restore it, and `tools/golden/README.md` the measurement.
"""
wallis(img::AbstractMatrix, mask::AbstractMatrix{Bool}, width::Integer, min_std::Real = 0.0) =
    wallis!(Matrix{Float32}(undef, size(img)), img, mask, width, min_std)

# `wallis` into `out`, which shares `img`'s axes. The local mean and standard deviation are still
# allocated per call.
function wallis!(out::AbstractMatrix{Float32}, img::AbstractMatrix, mask::AbstractMatrix{Bool},
                 width::Integer, min_std::Real = 0.0)
    axes(out) == axes(img) == axes(mask) || throw(DimensionMismatch(
        "out, img and mask must share axes"))
    w = Int(width)
    mean = _masked_boxmean(img, mask, w)
    sd = _masked_boxstd(img, mask, mean, w)
    return _normalize!(out, img, mask, mean, sd, min_std)
end

# `(img - center) / max(sd, min_std)` where `mask` holds and both statistics are finite, `NaN` elsewhere.
# A window with no contrast at all carries no texture to normalise, so the result there is undefined
# rather than infinite.
function _normalize!(out::AbstractMatrix{Float32}, img::AbstractMatrix, mask::AbstractMatrix{Bool},
                     center::AbstractMatrix{Float32}, sd::AbstractMatrix{Float32}, min_std::Real)
    floor_sd = Float32(min_std)
    @inbounds for i in eachindex(out)
        if !mask[i] || !isfinite(center[i]) || !isfinite(sd[i])
            out[i] = NaN32
            continue
        end
        s = max(sd[i], floor_sd)
        out[i] = s > 0 ? (Float32(img[i]) - center[i]) / s : NaN32
    end
    return out
end

"""
    wallis_highpass(img, mask, width, min_std = 0.0) -> Matrix{Float32}

[`WallisHighpass`](@ref): `(I − 2·box(I) + box(box(I))) / std(I)` over `width`-wide windows. Both box means
and the standard deviation are taken over valid pixels only, as [`wallis`](@ref) takes them. Invalid pixels
and pixels whose window has no contrast are `NaN`.
"""
wallis_highpass(img::AbstractMatrix, mask::AbstractMatrix{Bool}, width::Integer, min_std::Real = 0.0) =
    wallis_highpass!(Matrix{Float32}(undef, size(img)), img, mask, width, min_std)

# `wallis_highpass` into `out`, which shares `img`'s axes. The box means and the standard deviation are
# still allocated per call.
function wallis_highpass!(out::AbstractMatrix{Float32}, img::AbstractMatrix, mask::AbstractMatrix{Bool},
                          width::Integer, min_std::Real = 0.0)
    axes(out) == axes(img) == axes(mask) || throw(DimensionMismatch(
        "out, img and mask must share axes"))
    w = Int(width)
    mean = _masked_boxmean(img, mask, w)
    sd = _masked_boxstd(img, mask, mean, w)
    # `center` becomes `2·box(I) − box(box(I))`, so `img − center` is the second-order high-pass. A valid
    # pixel's own window holds it, so its box mean is finite and `mask` selects the means to average.
    center = _masked_boxmean(mean, mask, w)
    @inbounds for i in eachindex(center)
        center[i] = 2 * mean[i] - center[i]
    end
    return _normalize!(out, img, mask, center, sd, min_std)
end

# Box mean over valid pixels only, via separable running sums with a parallel count.
# The count is what makes it mask-aware: dividing by the window area would be wrong
# wherever any neighbour is invalid, which near a no-data border is everywhere.
#
# Remaining performance gap, measured rather than assumed: ~6x slower than cv2's
# `filter2D` at width 5 (8.1 ms against 1.3 ms on 1024²) and ~1.9x *faster* at width 21,
# because the cost here is flat in the window width and cv2's is not. Down from ~8x:
# `windowmean` now takes a count-free path when nothing is missing, which is the common
# case for whole-image filtering and is bit-identical since the sums stay Float64.
#
# Alternatives tried and rejected: transposing the intermediate to make both passes
# contiguous (5.5 ms, but two extra full-size copies), vectorising the recurrence across
# columns (13 ms — worse, the count-array traffic dominates), and Float32 accumulation
# (1.37x but changed results by 2e-6, since a running sum drifts across a whole row).
#
# A bandwidth estimate puts the floor at 0.4 ms, so what remains is per-element scalar work that
# cv2 vectorises; closing it would mean cache tiling. Not attempted, and the reason is the
# denominator rather than the gap: filtering runs once per image where correlation runs once per
# grid point, so this is a few percent of a run. `benchmark/README.md` carries the changes that were
# measured, and the ones measured but not implemented.
_masked_boxmean(img::AbstractMatrix, mask::AbstractMatrix{Bool}, w::Int) =
    _masked_boxmean!(Matrix{Float32}(undef, size(img)), img, mask, w, nothing)

# `scratch`, when given, is the NaN-encoded copy this would otherwise allocate. Supplying it is what
# makes a per-block call allocation-free; `nothing` allocates as before.
#
# **Its element type follows the image's, not a fixed `Float32`.** The dense path above sums `img`
# directly, in whatever type it is; this path copies through `promote_type(eltype(img), Float32)` —
# `Float32` for every real sensor type (`UInt8`, `Int16`, `Int32`, `Float32` itself), `Float64` only
# for genuinely `Float64` input, where encoding through a fixed `Float32` scratch would narrow before
# `windowmean!` ever sums it. `Float32` is the floor rather than `eltype(img)` itself because the
# encoding needs a `NaN`, which no integer type has. `dev/CORRECTNESS.md` item 1c is the measurement
# that two code paths disagreeing on a `Float64` image is what this closes.
function _masked_boxmean!(out::AbstractMatrix{Float32}, img::AbstractMatrix,
                          mask::AbstractMatrix{Bool}, w::Int,
                          scratch::Union{Nothing,AbstractMatrix{<:AbstractFloat}})
    # The copy exists only to encode invalidity as NaN, which is what makes the running sum
    # skip those pixels. With nothing masked there is nothing to encode, so read `img`
    # directly — `windowmean!` is generic in its input. On a gap-free image, which is the
    # common case for whole-image filtering, that removes a full-size temporary and a pass.
    #
    # `hasnan` is left to `windowmean!` to determine rather than asserted false: a fully valid
    # mask says every pixel is *marked* usable, not that none of them is NaN, and claiming
    # otherwise would silently take the dense path over an image that needs the masked one.
    all(mask) && return windowmean!(out, img, w)

    T = promote_type(eltype(img), Float32)
    masked = isnothing(scratch) ? Matrix{T}(undef, size(img)) : scratch
    axes(masked) == axes(img) || throw(DimensionMismatch(
        "scratch must share axes with the image"))
    eltype(masked) == T || throw(ArgumentError(
        "scratch must be Matrix{$T} for a $(eltype(img)) image, got $(typeof(masked))"))
    gaps = false
    @inbounds for i in eachindex(masked)
        if mask[i]
            v = T(img[i])
            masked[i] = v
            gaps |= isnan(v)
        else
            masked[i] = T(NaN)
            gaps = true
        end
    end
    # Tracked during the copy rather than rescanned afterwards: this loop already knows
    # whether it wrote a NaN, and `windowmean` would otherwise spend a full extra pass
    # rediscovering it.
    return windowmean!(out, masked, w; hasnan = gaps)
end

# Standard deviation over a `w`-wide window, as `sqrt(E[x²] - E[x]²)` clipped at zero.
#
# **This form is numerically poor and is used for agreement, not because it is right.** It is a
# difference of two large, nearly equal quantities, so it cancels catastrophically on a bright
# low-contrast window: measured against an exact `Float64` result on a 256² scene of mean 130 and
# standard deviation 25 at `width = 5`, it is off by a median of 0.54 and up to 5.79, where squaring the
# deviations about the measured mean is off by a median of 1.5e-6. The cancellation can also drive the
# variance negative, which is why it is clipped — without the clip the square root is `NaN` and the `NaN`
# propagates into the validity mask, silently discarding data.
#
# It is what `_preprocess_filt_std` computes (`autoRIFT.py:47-56`), and reproducing it is the whole
# reason: the accurate form moves 90% of a filtered scene by a median of 0.113 on a field clamped to ±3,
# and on `LT05_L1GS_001013` it moves the band-reject's decision. `dev/CORRECTNESS.md` item 4 is the
# standing debt to put the stable form back once the golden set agrees.
#
# The means are held in `Float32`, which is where the cancellation has to happen: `cv2.filter2D` returns
# the input's depth, so the reference subtracts two `Float32` arrays and a `Float64` intermediate here
# would be *more* accurate and therefore differently wrong.
#
# Bessel-corrected by the window *area*, `sqrt(w² / (w² - 1))`, which is a constant and so
# costs one multiply. It is deliberately not the per-window valid count: the reference scales by
# the kernel area regardless of how many neighbours were usable, and matching it is what keeps
# `WallisGapfill`'s `std_cutoff` — an absolute threshold on this quantity — mean the same thing
# here as there. At width 5 the factor is 1.0206, so omitting it would shift every `Wallis`
# output by 2% and move which pixels the gap filler treats as low-contrast.
function _masked_boxstd(img::AbstractMatrix, mask::AbstractMatrix{Bool},
                        mean::AbstractMatrix{Float32}, w::Int)
    # Same `promote_type` floor as `_masked_boxmean!`, and for the same reason: squaring a value
    # already narrowed to `Float32` would disagree with `_masked_boxmean!`'s own precision on a
    # `Float64` image, which is exactly the inconsistency `dev/CORRECTNESS.md` item 1c closes — one
    # `wallis` call's mean and variance have to narrow at the same point, or not at all.
    T = promote_type(eltype(img), Float32)
    sq = Matrix{T}(undef, size(img))
    gaps = false
    @inbounds for i in eachindex(sq)
        if mask[i] && isfinite(mean[i])
            v = T(img[i])
            sq[i] = v * v
        else
            sq[i] = T(NaN)
            gaps = true
        end
    end
    # `windowmean` ignores NaN, so this averages over valid neighbours only, and the
    # loop above already established whether there are any.
    msq = windowmean(sq, w; hasnan = gaps)
    bessel = _bessel_factor(w)
    @inbounds for i in eachindex(msq)
        m = mean[i]
        msq[i] = sqrt(max(msq[i] - m * m, 0.0f0)) * bessel
    end
    return msq
end

# `sqrt(n / (n - 1))` for a `w`-by-`w` window. `w == 1` has no spread to correct, and the
# expression would divide by zero, so it is 1 there.
function _bessel_factor(w::Int)
    n = w * w
    return n > 1 ? Float32(sqrt(n / (n - 1))) : 1.0f0
end

# Erode a validity mask by a `w`-wide window: a pixel stays valid only if every pixel in
# its window is valid. The sliding minimum over a 0/1 encoding does exactly that, and is
# O(1) per pixel in the window width — which matters because the widths here reach 21.
#
# A whole-array shortcut first, because it is the common case and it is free to check: if
# nothing is masked, eroding changes nothing. That skips three full-size temporaries and
# two passes on every gap-free image, which is most of them.
_erode_mask(mask::AbstractMatrix{Bool}, w::Int) =
    _erode_mask!(Matrix{Bool}(undef, size(mask)), mask, w)

function _erode_mask!(out::AbstractMatrix{Bool}, mask::AbstractMatrix{Bool}, w::Int)
    if all(mask)
        copyto!(out, mask)
        return out
    end
    f = Matrix{Float32}(undef, size(mask))
    @inbounds for i in eachindex(f)
        f[i] = mask[i] ? 1.0f0 : 0.0f0
    end
    # No NaN by construction, so the sliding minimum takes its cheap path directly.
    lo = windowmin(f, w)
    @inbounds for i in eachindex(out)
        out[i] = lo[i] > 0.5f0
    end
    return out
end

# ---------------------------------------------------------------------------
# Non-finite replacement
# ---------------------------------------------------------------------------

"""
    replace_nonfinite(pair::ImagePair) -> ImagePair

Replace non-finite pixels with zero, leaving the element type alone.

Images reach the correlator in the caller's own type, so `Int16` sensor data is correlated as
`Int16`. The correlator widens per element where it must (chips to `Float32`, sums to `Float64`).
"""
replace_nonfinite(pair::ImagePair) = ImagePair(
    replace_nonfinite(pair.reference, pair.reference_valid),
    replace_nonfinite(pair.secondary, pair.secondary_valid))

# An integer image cannot hold a non-finite value, so there is nothing to replace and the
# copy is the whole operation.
"""
    replace_nonfinite(img, mask) -> (replaced, mask)

Per-image form: replaces non-finite pixels of `img` with zero in a copy and returns it with a copy of
`mask`.
"""
replace_nonfinite(img::AbstractMatrix{<:Integer}, mask::AbstractMatrix{Bool}) =
    (copy(img), copy(mask))

# Float and complex share one method: `isfinite` of a complex number is false if either
# component is, so the same test and the same replacement serve both. Zero keeps downstream
# arithmetic finite, and the mask is what records that those pixels carry no information.
function replace_nonfinite(img::AbstractMatrix{<:Union{AbstractFloat,Complex}},
                           mask::AbstractMatrix{Bool})
    out = similar(img)
    @inbounds for i in eachindex(out)
        v = img[i]
        out[i] = isfinite(v) ? v : zero(v)
    end
    return out, copy(mask)
end

"""
    AutoRIFT.replace_nonfinite!(img, mask) -> (img, mask)

[`replace_nonfinite`](@ref)'s substitution applied to `img` itself, returning it.

For a caller that owns `img` and does not need the original. `mask` is returned unchanged.

Accepts the same element types as the allocating form (integer, floating-point, complex); any other
element type raises a `MethodError`.
"""
replace_nonfinite!(img::AbstractMatrix{<:Integer}, mask::AbstractMatrix{Bool}) = (img, mask)

function replace_nonfinite!(img::AbstractMatrix{<:Union{AbstractFloat,Complex}},
                            mask::AbstractMatrix{Bool})
    for i in eachindex(img)
        v = img[i]
        isfinite(v) || (img[i] = zero(v))
    end
    return (img, mask)
end

# ---------------------------------------------------------------------------
# Destriping: a frequency-domain band reject along one scan direction
# ---------------------------------------------------------------------------

"""
    destripe(img, mask, m::Destripe) -> Matrix{Float32}

`img` with the stronger of its two scan-direction noise bands rejected, or only clamped if neither
dominates.

Landsat 4 and 5's Multispectral Scanner leaves coherent banding along one scan direction. The stripes
occupy a thin line through the Fourier origin that can be removed without touching the texture that
correlation needs, so this is a frequency-domain filter.

The sequence follows the reference (`autoRIFT.py:207-243`):

  1. Clamp to `±m.clamp` and set non-finite values to zero. The input is expected to be
     [`Wallis`](@ref)-normalized. This step also applies when no band is rejected.
  2. `fftshift(fft2)`, putting zero frequency at the center where the band masks are built.
  3. Threshold the power spectrum at `mean + m.sigma * std`. The band sums below count cells above
     that threshold rather than summing power, so one very bright cell cannot outvote a broad ridge.
  4. Sum inside two band masks, one per scan direction.
  5. Reject the stronger band only if one sum exceeds the other by `m.ratio` and the larger sum
     exceeds `m.power_threshold`.

`mask` is the valid domain: the output is zero outside it.
"""
function destripe(img::AbstractMatrix{<:Real}, mask::AbstractMatrix{Bool}, m::Destripe)
    axes(img) == axes(mask) || throw(DimensionMismatch(
        "image and mask must share axes: $(axes(img)) vs $(axes(mask))"))
    Base.require_one_based_indexing(img, mask)

    clamped = Matrix{Float32}(undef, size(img))
    lo, hi = Float32(-m.clamp), Float32(m.clamp)
    @inbounds for i in eachindex(clamped, img)
        v = Float32(img[i])
        # `NaN` to zero rather than propagating: a single non-finite cell would poison the whole
        # transform, and the reference zeroes it for the same reason.
        clamped[i] = isfinite(v) ? Base.clamp(v, lo, hi) : 0.0f0
    end

    band_a = _reject_band(size(img), m.cross_track, m)
    band_b = _reject_band(size(img), m.along_track, m)

    spectrum = FFTW.fftshift(whole_cfft(ComplexF32.(clamped), FFTW_FORWARD))
    power = abs.(spectrum)
    # A cell counts if it stands `sigma` deviations above the mean. Counting cells rather than summing
    # power is what keeps one bright spike from deciding the comparison.
    #
    # The moments in `Float64` over a `Float32` array, and the deviation about the mean rather than
    # `E[x²] − E[x]²`: a power spectrum spans many orders of magnitude, so the difference-of-squares form
    # loses most of its significant digits here. `REFERENCE.md` records the same choice for `Wallis`, where
    # it measured ~360,000x more accurate. NumPy's `std` is the population form, `n` and not `n - 1`, and
    # that is matched — on an array of millions the distinction is immaterial to the threshold, but stating
    # it costs nothing and guessing it wrong is invisible.
    threshold = let n = length(power)
        μ = sum(Float64, power) / n
        σ² = sum(x -> (Float64(x) - μ)^2, power) / n
        Float32(μ + m.sigma * sqrt(σ²))
    end
    # `== 1` here and a proportional multiply below, which is the reference's own split: a partially
    # covered cell does not count toward either band's power but is still partially rejected.
    sum_a = 0
    sum_b = 0
    @inbounds for i in eachindex(power)
        power[i] > threshold || continue
        band_a[i] == 1.0f0 && (sum_a += 1)
        band_b[i] == 1.0f0 && (sum_b += 1)
    end

    strongest = max(sum_a, sum_b)
    weakest = min(sum_a, sum_b)
    # `weakest == 0` with a nonzero `strongest` is an infinite ratio, which passes; both zero does not.
    dominates = strongest > 0 && (weakest == 0 || strongest / weakest >= m.ratio)
    if !(dominates && strongest > m.power_threshold)
        # Declined. The clamped image is the answer, zeroed outside the domain.
        @inbounds for i in eachindex(clamped)
            mask[i] || (clamped[i] = 0.0f0)
        end
        return clamped
    end

    reject = sum_a > sum_b ? band_a : band_b
    @inbounds for i in eachindex(spectrum)
        spectrum[i] *= (1.0f0 - reject[i])
    end
    # `ifft`: the backward transform scaled by `1/n`, the factor computed as AbstractFFTs computes it
    # and applied to the real part, which is the real part of the scaled value.
    out = whole_cfft(FFTW.ifftshift(spectrum), FFTW_BACKWARD)
    scale = one(Float32) / length(out)
    result = Matrix{Float32}(undef, size(img))
    @inbounds for i in eachindex(result)
        result[i] = mask[i] ? real(out[i]) * scale : 0.0f0
    end
    return result
end

# The band-reject mask for one scan direction: a `2 * band_half`-row horizontal band through the centre,
# with a `2 * notch_half`-column vertical notch removed, rotated to `angle` degrees about the image centre.
#
# The notch is what preserves the low frequencies. A band through the origin would reject the image's own
# broad structure along with the stripes, so the columns nearest the centre are excluded and only the
# high-frequency wings of the band are rejected.
#
# **The rotation is bilinear and the consumer tests `== 1`.** `warpAffine` interpolates, so a rotated 0/1
# mask has fractional values along its edge, and the reference keeps only the cells that stayed exactly one
# (`autoRIFT.py:225-226`). Nearest-neighbour or rounding would select a wider band and reject more.
function _reject_band(sz::Tuple{Int,Int}, angle::Real, m::Destripe)
    ny, nx = sz
    base = zeros(Float32, ny, nx)
    # `floor` for the band's own extent and the true half-extent for the rotation centre, which differ by
    # half a pixel on an even axis. Both are the reference's (`:207-212`).
    cy, cx = fld(ny, 2), fld(nx, 2)
    rows = max(cy - m.band_half + 1, 1):min(cy + m.band_half, ny)
    cols = max(cx - m.notch_half + 1, 1):min(cx + m.notch_half, nx)
    base[rows, :] .= 1.0f0
    base[:, cols] .= 0.0f0
    # The **float** mask, not the `== 1` selection. The reference rejects with `fft * (1 - filter)`
    # (`autoRIFT.py:219`), so a cell the rotation covers partially is attenuated in proportion; only its
    # *power comparison* takes `filter == 1` (`:208-209`). Returning the selection here would keep every
    # partially covered cell in full, which is a thin ring of frequencies around the band's rotated edge.
    return _rotate_bilinear(base, Float64(angle), (nx / 2, ny / 2))
end

# `A` rotated by `angle` degrees about `centre = (x, y)`, sampled bilinearly, zero outside — which is
# `cv2.warpAffine` of a `cv2.getRotationMatrix2D` at its defaults.
#
# Written here rather than through `resample`: that resizes on a size ratio and has no rotation, and the
# matrix convention is the thing to get right. `getRotationMatrix2D(centre, angle, 1)` builds the *forward*
# map with `+angle` counter-clockwise in a y-down image, and `warpAffine` applies it as an inverse lookup —
# so a destination pixel reads the source at the angle's negation about the same centre.
function _rotate_bilinear(A::AbstractMatrix{Float32}, angle::Real, centre::Tuple{Real,Real})
    ny, nx = size(A)
    cx, cy = Float64(centre[1]), Float64(centre[2])
    s, c = sincosd(Float64(angle))
    # `getRotationMatrix2D(centre, angle, 1)` reduced to the six coefficients `warpAffine` iterates:
    # `sx = m0*x + m1*y + m2` and `sy = m3*x + m4*y + m5`, over 0-based destination coordinates.
    #
    # **The rotation direction is the trap, and matching counts hide it.** A rotation is area-preserving,
    # so the *count* of selected cells is identical under either sign: measured on the pinned fixtures,
    # 3,804 cells under both with 3,120 of them in different places. Only the positions catch it.
    m0, m1, m2 = c, -s, cx * (1 - c) + s * cy
    m3, m4, m5 = s, c, -s * cx + cy * (1 - c)
    # OpenCV's fixed-point pipeline, reproduced exactly rather than approximated by a `Float64`
    # coordinate rounded once. `AB_BITS = max(10, INTER_BITS) = 10` and `INTER_BITS = 5`, so the column
    # and row contributions are each rounded to 1/1024 and accumulated as integers, the sum is shifted to
    # 1/32, and the low five bits index a weight table built from exactly `i/32`.
    #
    # The distinction is load-bearing twice over. **The 1/32 snap decides membership**: the consumer tests
    # `== 1` (`autoRIFT.py:225-226`), and a coordinate within 1/64 of an integer snaps onto it so the
    # neighbour's weight is exactly zero — a cell a `Float64` bilinear puts at 0.993903 is kept at 1.0
    # instead. On an odd-sized mask at 45 degrees that is 60 of 3,720 cells. **And the 1/1024 accumulation
    # decides the rest**: rounding the two contributions separately moves a coordinate sitting within
    # 1/1024 of a 1/64 boundary to the other side of the snap, which is a whole quantum in the mask.
    adelta = [round(Int, m0 * x * 1024) for x in 0:(nx - 1)]
    bdelta = [round(Int, m3 * x * 1024) for x in 0:(nx - 1)]
    out = zeros(Float32, ny, nx)
    @inbounds for i in 1:ny
        y = i - 1
        # `round_delta = AB_SCALE / INTER_TAB_SIZE / 2`, which makes the shift below round to nearest
        # rather than truncate.
        X0 = round(Int, (m1 * y + m2) * 1024) + 16
        Y0 = round(Int, (m4 * y + m5) * 1024) + 16
        for j in 1:nx
            X = (X0 + adelta[j]) >> 5
            Y = (Y0 + bdelta[j]) >> 5
            # Arithmetic shifts, so a negative coordinate floors rather than truncating toward zero —
            # which is what keeps the weight index non-negative on the far side of the centre.
            x0 = X >> 5
            y0 = Y >> 5
            (x0 < -1 || y0 < -1 || x0 > nx - 1 || y0 > ny - 1) && continue
            # `Float32`, as `initInterTab2D` builds the table and `remapBilinear` accumulates for a
            # single-precision destination.
            fx = Float32(X & 31) / 32.0f0
            fy = Float32(Y & 31) / 32.0f0
            at(yy, xx) = (0 <= xx <= nx - 1 && 0 <= yy <= ny - 1) ? A[yy + 1, xx + 1] : 0.0f0
            out[i, j] = (1 - fy) * (1 - fx) * at(y0, x0) + (1 - fy) * fx * at(y0, x0 + 1) +
                        fy * (1 - fx) * at(y0 + 1, x0) + fy * fx * at(y0 + 1, x0 + 1)
        end
    end
    return out
end

"""
    preprocess(img, mask, m::Destripe) -> (Matrix{Float32}, Matrix{Bool})

`destripe`, with the mask passed through unchanged. A frequency-domain filter has no window, so the
mask is not eroded as it is for the local filters.
"""
preprocess(img::AbstractMatrix{<:Real}, mask::AbstractMatrix{Bool}, m::Destripe) =
    (destripe(img, mask, m), collect(mask))
