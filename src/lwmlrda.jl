"""
    lwmlrda(; kwargs...)
    lwmlrda(X, y::Vector{String}; kwargs...) 
k-Nearest-Neighbours locally weighted MLR-based discrimination (kNN-LWMLR-DA).
* `X` : X-data (n, p).
* `y` : Univariate class membership (n). Must be a vector of `String`.
Keyword arguments:
* `metric` : Type of dissimilarity used to select the neighbors and to compute the weights 
    (see function `getknn`). Possible values are: `:eucl` (Euclidean), `:mah` (Mahalanobis), 
    `:sam` (spectral angular distance), `:cos` (cosine distance), `:cor` (correlation distance).
* `h` : A scalar defining the shape of the weight function computed by function `winvs`. Lower is h, 
    sharper is the function. See function `winvs` for details (keyword arguments `criw` and `squared` of 
    `winvs` can also be specified here).
* `k` : The number of nearest neighbors to select for each observation to predict.
* `tolw` : For stabilization when very close neighbors.
* `scalx` : Symbol defining the X column scaling. Possible values are: `:none` (default), `:std` (uncorrected STD), 
    `:prt` (Pareto) and `:mad` (MAD). If not `:none`, (a) each column of the global `X` is scaled (before 
    the computation of the distances and local weights), and (b) the X scaling is also done within each 
    neighborhood (local level) before the weighted MLR.
* `verbose` : Boolean. If `true`, predicting information are printed.

This is the same principle as function `lwmlr` except that MLR-DA models, instead of MLR models, are fitted on the 
neighborhoods.

# Examples
```julia
using Jchemo, JchemoData, JLD2
path_jdat = dirname(dirname(pathof(JchemoData)))
db = joinpath(path_jdat, "data/iris.jld2")
@load db dat
@names dat
@head dat.X
X = dat.X[:, 1:4]
y = dat.X[:, 5]
n = nro(X)
ntest = 30
s = samprand(n, ntest)
Xtrain = X[s.train, :]
ytrain = y[s.train]
Xtest = X[s.test, :]
ytest = y[s.test]
ntrain = n - ntest
(ntot = n, ntrain, ntest)
tab(ytrain)
tab(ytest)

metric = :mah
h = 2. ; k = 10
model = lwmlrda(; metric, h, k) 
fit!(model, Xtrain, ytrain)
@names model
@names fitm = model.fitm

fitm.lev
fitm.ni

res = predict(model, Xtest) ; 
@names res 
res.listnn
res.listd
res.listw
@head res.pred
errp(res.pred, ytest)
conf(res.pred, ytest).cnt
errp(res.pred, ytest)
conf(res.pred, ytest).cnt
```
""" 
lwmlrda(; kwargs...) = JchemoModel(lwmlrda, nothing, kwargs)

function lwmlrda(X, y::Vector{String}; kwargs...) 
    X = ensure_mat(X)
    Q = eltype(X) 
    par = recovkw(ParLwmlr{Q}, kwargs).par
    taby = tab(y)
    csx = cscale(X; centrx = :none, scalx = par.scalx)
    Lwmlrda(X, y, csx, taby.n, taby.lev, par)  
end

"""
    predict(object::Lwmlrda, X)
Compute y-predictions from the fitted model.
* `object` : The fitted model.
* `X` : X-data for which predictions are computed.
""" 
function predict(object::Lwmlrda, X)
    X = ensure_mat(X)
    # Getknn
    metric = object.par.metric
    k = object.par.k
    h = object.par.h
    criw = object.par.criw
    squared = object.par.squared
    tolw = object.par.tolw
    if object.par.scalx != :none
        X1 = fscale(object.X, object.csx.scales)
        X2 = fscale(X, object.csx.scales)
        res = getknn(X1, X2; metric, k)
    else
        res = getknn(object.X, X; metric, k)
    end
    listw = similar(res.d)
    Threads.@threads for i in eachindex(res.d)
        w = winvs(res.d[i]; h, criw, squared)
        @. w[w < tolw] = tolw
        listw[i] = w
    end
    # End
    # In each neighborhood, the observation weights used in 'algo' are given by listw
    reslocw = locw(object.X, object.y, X; listnn = res.ind, listw, algo = mlrda, store = object.par.store, 
        verbose = object.par.verbose)
    (pred = reslocw.pred, fitm = reslocw.fitm, listnn = res.ind, listd = res.d, listw)
end

