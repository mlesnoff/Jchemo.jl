"""
    hotelling(X::AbstMatVec{Q}, y::Vector{String}; digits::Int = 5) where {Q<:Float}
Two-sample Hotelling's T-squared test.
* `X` : Matrix (n, p) or vector (n).
* `y` : A categorical variable (2-class membership) (n). Must be a vector of `String`.
Keyword arguments:
* `digits` : Nb. digits for the outputs.

# Examples 
```julia
using Jchemo, JchemoData, JLD2, StatsModels
path_jdat = dirname(dirname(pathof(JchemoData)))
db = joinpath(path_jdat, "data/reaction_bertinetto.jld2")
@load db dat
@names dat
datf = dat.datf
n = nro(datf)
tab(datf; group = [:temp, :catal])  # balanced design
##
Y = Matrix(datf[:, [:y1, :y2]])
fact = datf.catal
tab(fact)

hotelling(Y, fact)

test = :wilks 
#test = :pillai
#test = :hotelling
#test = :roy
B = matB(Y, fact, pweight(ones(n))).B
W = matW(Y, fact, pweight(ones(n))).W
@show wilks(B / W)[test]
manova(Y, @formula(0 ~ catal), datf; test)
```
"""
function hotelling(X::AbstMatVec{Q}, y::Vector{String}; digits::Int = 5) where {Q<:Float}
    n, p = size(X)
    res = matWc(X, y)
    ni = res.ni 
    xcenters = aggmean(X, y).X
    xdif = xcenters[2, :] - xcenters[1, :]
    FW = cholesky(Hermitian(res.W))  # W^-1 * xdif = FW \ xdif
    t2 = ni[1] * ni[2] / n * dot(xdif, FW \ xdif)
    F = (n - p - 1) / ((n - 2) * p) * t2
    dfnum = p
    dfden = n - p - 1
    d = Distributions.FDist(dfnum, dfden)
    pval = Distributions.ccdf(d, F)
    res = round.((t2, F, dfnum, dfden, pval); digits)
    (; zip((:t2, :F, :dfnum, :dfden, :pval), res)...)
end
