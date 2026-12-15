"""
    sampcla(x::Vector{String}, k::Union{Int, AbstractVector{Int}}, y = nothing; seed::Union{Nothing, Int} = nothing)
Build training vs. test sets using a stratified sampling.  
* `x` : Class membership (n) of the observations. Must be a vector of `String`.
* `k` : Nb. (if integer value) or proportion [0, 1] (if floating value) of test observations to sample 
    in each class. If `k` is a single value, the same valye is applied to ecah class. Alternatively, 
    `k` can be a vector of length equal to the nb. of classes in `x`.
* `y` : Quantitative variable (n) used if systematic sampling.
Keyword arguments:
* `seed` : Eventual seed for the `Random.MersenneTwister` generator.  

For integer values, In each class 'i' (with 'ni' observations), the nb. of sampled test observations is 
ki = `k`, or ki = `k[i]` if `k` is a vector. Same for float values (proportions).

Two outputs are returned (= row indexes of the data): 
* `train` (n - m),
* `test` (m), 
where m = sum(ki).

If `y = nothing`, the sampling of the test observations in each class is random, else it is 
systematic over the sorted `y` (see the principle in function `sampsys`).

# References
Naes, T., 1987. The design of calibration in near infra-red reflectance analysis by clustering. 
Journal of Chemometrics 1, 121-134.

# Examples
```julia
using Jchemo
x = string.(repeat(1:3, 5))
n = length(x)
tab(x)

k = 2 
res = sampcla(x, k)
res.test
x[res.test]
tab(x[res.test])

sampcla(x, k; seed = 123)

y = rand(n)
res = sampcla(x, k, y)
res.test
x[res.test]
tab(x[res.test])

pct = .3
res = sampcla(x, pct)
res.test
x[res.test]
tab(x[res.test])
```
""" 
function sampcla(x::Vector{String}, k::Union{Int, AbstractVector{Int}}, y = nothing; seed::Union{Nothing, Int} = nothing)
    n = length(x)
    tabx = tab(x)
    lev = tabx.lev
    ni = tabx.n
    nlev = length(lev)
    if length(k) == 1
        k = fill(k, nlev)
    end
    s = list(AbstractVector{Int}, nlev)
    @inbounds for i in eachindex(lev)
        k[i] = min(k[i], ni[i])
        zs = findall(x .== lev[i])
        if isnothing(y)
            s[i] = StatsBase.sample(MersenneTwister(seed), zs, k[i]; replace = false)
        else
            y = ensure_vec(y)
            u = sampsys(y[zs], k[i]).test
            s[i] = zs[u]
        end
    end
    s = reduce(vcat, s)
    zn = collect(1:n)
    (train = zn[setdiff(1:end, s)], test = s, ni, lev, k)
end

function sampcla(x::Vector{String}, k::Union{Q, AbstractVector{Q}}, y = nothing; seed::Union{Nothing, Int} = nothing) where Q<:Float
    tabx = tab(x)
    lev = tabx.lev
    ni = tabx.n
    nlev = length(lev)
    if length(k) == 1
        k = fill(k, nlev)
    end
    k_int = round.(Int, k .* ni)
    sampcla(x, k_int, y; seed = seed)
end
