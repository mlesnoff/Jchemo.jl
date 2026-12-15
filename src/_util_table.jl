"""
    tab(X::AbstractArray)
    tab(datf::DataFrame; group = nothing)
Tabulation of categorical variables.
* `X` : A categorical array or variable to tabulate.
* `datf` : A dataframe containing categorical variable(s) to tabulate.
Specific for a dataset:
* `group` : Vector of the names (String or Symbol) of the categorical variables to tabulate in dataframe `datf` 
    (by default, all the columns of `datf`).

The function returns sorted levels. It does not support inputs of type `Any`.

# Examples
```julia
using Jchemo, DataFrames

x = rand(1:3, 20)

res = tab(x)
res.lev
res.n

tab(string.(x))

n = 20
X = hcat(rand(["1"; "2"], n), rand(["a", "b", "c"], n))
datf = DataFrame(X, [:v1, :v2])

tab(X[:, 2])
tab(X)

tab(datf)
tab(datf; group = [:v2])
tab(datf; group = [:v1, :v2])
```
"""
function tab(X::AbstractArray)
    res = StatsBase.countmap(X)
    res_sort = sort(collect(res); by = p -> p.first)
    DataFrame(lev = first.(res_sort), n = last.(res_sort))
end

function tab(datf::DataFrame; group = nothing)
    dat = copy(datf)
    if isnothing(group) ; group = names(dat) ; end
    dat.n = ones(Int, nro(dat))
    Q = eltype(group)
    res = aggstat(dat; sel = [Q(:n)], group, algo = sum)
    res
end

# Not exported
function tabv(X::AbstractArray)
    res = StatsBase.countmap(X)
    res_sort = sort(collect(res); by = p -> p.first)
    (val = last.(res_sort), lev = first.(res_sort))
end
# End

"""
    tabdupl(x::AbstractVector)
Tabulate duplicated values in a vector.
* `x` : A vector (n).

# Examples
```julia
using Jchemo

x = ["a", "b", "c", "a", "b", "b"]
#x = rand(1:5, 10)
tab(x)
res = tabdupl(x)
res.lev
res.n
```
"""
function tabdupl(x::AbstractVector)
    z = tab(x)
    s = z.n .> 1
    u = z.lev[s]
    tab(x[in(u).(x)])
end

"""
    tabcont(x::AbstractVector{Q}, q::AbstractVector{Q}) where {Q<:Float}
Tabulate a continuous variable.
* `x` : A continuous variable (n).
* `q` : Numerical values (K) separating the class levels from `x`.  

The function returns K + 1 levels. For a given value x of vector `x` and `q` a vector 
of length K: 
* x <= q[1]             : ==> 1 
* q[1] < x <= q[2]      : ==> 2 
* etc.
* q[K - 1] < x <= q[K]  : ==> K 
* q[K] < x              : ==> K + 1 

# Examples
```julia
using Jchemo

x = rand(100)
q = [.01; .5; .500001; .9; 1.1]

res = tabcont(x, q)
sum(res.n)
```
"""
function tabcont(x::AbstractVector{Q}, q::AbstractVector{Q}) where {Q<:Float}
    bin = mbin(q)
    nbin = length(bin)
    lev = string.(collect(1:nbin))
    v = recod_contbylev(x, q)
    resv = tab(v)
    val = zeros(Int, nbin)
    for i in eachindex(lev) 
        k = findfirst(lev[i] .== resv.lev)
        if !isnothing(k)
            val[i] = resv.n[k]
        end
    end
    val
    DataFrame(bin = bin, lev = lev, n = val)
end

"""
    mbin(q::AbstractVector{Q}) where {Q<:Float}
Build histogram-bin intervals.
* `q` : Numerical values (K) defining the limits of the intervals. 

For a given vector `q` of length K, the function returns K + 1 intervals: 
* (-Inf, q[1]]
* (q[1], q[2]]
* etc.
* (q[K - 1], q[K]]
* (q[K], Inf)

# Examples
```julia
using Jchemo

q = [.01; .5; .500001; .9; 1.1]
mbin(q)
```
"""
function mbin(q::AbstractVector{Q}) where {Q<:Float}
    zq = vcat(-Inf, q, Inf)
    bin = list(AbstractVector{Q}, length(q) + 1)
    for i in eachindex(bin)
        bin[i] = [zq[i]; zq[i + 1]]
    end
    bin
end




